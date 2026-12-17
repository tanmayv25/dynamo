// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a host accepts from a plugin and from a connection.
//!
//! | Case | What the host does |
//! |---|---|
//! | The plugin does not list the host kind | [`accept_plugin`] refuses the plugin; no `connect` |
//! | `connect` gives an invalid-argument error | A configuration error: [`is_configuration_error`] |
//! | A description is not valid | [`accept`] rejects the connection |
//! | Two entries have the same endpoint name | [`accept`] rejects the connection |
//! | The connection has no entries | [`accept`] rejects the connection |
//! | An entry has a payload that the host does not serve | The entry is off: [`Accepted::off`] |
//! | A tokens entry does not declare the shape of the calls of the host | The entry is off: [`Accepted::off`] |
//!
//! After a rejection the host prints the reason and calls `close`. No entry of a rejected
//! connection is registered.

use std::collections::HashSet;

use super::NOT_BUILT;
use crate::connection::{EnginePlugin, Entry, HostKind, KvEventSource, PayloadKind, StreamShape};
use crate::disagg::DisaggregationMode;
use crate::error::{BackendError, DynamoError, ErrorType, invalid_argument};
use crate::worker::validate_llm_model_input;

/// The reason of the rejection of a connection that has no entries.
pub const NO_ENTRIES: &str = "a connection with no entries is not built on this branch";

/// The reason of the rejection of a connection that has more than one entry that is on.
pub const MORE_THAN_ONE_ENTRY: &str =
    "more than one entry for each engine is not built on this branch";

/// The reason of the rejection of a pushed KV event source on the direct host.
pub const PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST: &str =
    "KV events that the plugin pushes are not built on the direct host on this branch";

/// The reason of an entry that is off because it does not declare the shape of the calls that
/// a host of this branch sends: one item in, and a stream out.
pub const NO_SHAPE_OF_THE_HOST: &str = "the entry does not declare one item in and many items out; \
     other shapes are not built on this branch";

/// Why a host does not serve a plugin or a connection. As a [`DynamoError`] it has the class
/// invalid argument: a rejection is a configuration error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejection {
    reason: String,
}

impl Rejection {
    fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }

    /// The reason, as the host prints it.
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.reason)
    }
}

impl std::error::Error for Rejection {}

impl From<Rejection> for DynamoError {
    fn from(rejection: Rejection) -> Self {
        invalid_argument(rejection.reason)
    }
}

/// An entry that the host does not serve, with the reason. The host does not register it. Its
/// capability report has the reason.
pub struct OffEntry {
    /// The entry.
    pub entry: Entry,
    /// Why the entry is off.
    pub reason: String,
}

/// The entries of a connection that the host accepts.
pub struct Accepted {
    /// The entry that the host serves. A host of this branch serves one entry for each engine.
    pub served: Entry,
    /// The entries that are off, in the order of the connection.
    pub off: Vec<OffEntry>,
}

/// True if the error is a configuration error: its class is invalid argument. The host prints
/// the reason, and the operator must change something. The direct host waits
/// [`REJECTED_WAIT`](super::limits::REJECTED_WAIT) before the next `connect`. The sidecar host
/// exits.
pub fn is_configuration_error(error: &DynamoError) -> bool {
    matches!(
        error.error_type(),
        ErrorType::InvalidArgument | ErrorType::Backend(BackendError::InvalidArgument)
    )
}

/// Check that the plugin lists the kind of this host. A host calls it when it starts, and
/// makes no `connect` to a plugin that it refuses.
pub fn accept_plugin(plugin: &dyn EnginePlugin, host: HostKind) -> Result<(), Rejection> {
    if plugin.hosts().contains(&host) {
        return Ok(());
    }
    Err(Rejection::new(format!(
        "the plugin does not support the {host} host"
    )))
}

/// Check the entries of a connection and give the ones that the host serves.
///
/// The KV routing switch of an entry is `Description.worker.enable_kv_routing`.
///
/// The host rejects the connection when:
/// - it has no entries;
/// - a description is not valid: no served name, no shape, a role that its payload does not
///   have, KV event sources with no KV block size, or a tokens entry whose model input is not
///   tokens;
/// - two entries have the same endpoint name;
/// - no entry is on, or more than one;
/// - the direct host gets a pushed KV event source and KV routing is on.
///
/// An entry with the frames or the JSON payload is off: the hosts of this branch serve the
/// tokens payload only. A tokens entry that does not declare one item in and many items out is
/// off too: each call that a host of this branch sends has that shape.
pub fn accept(host: HostKind, entries: Vec<Entry>) -> Result<Accepted, Rejection> {
    if entries.is_empty() {
        return Err(Rejection::new(NO_ENTRIES));
    }
    for entry in &entries {
        check_description(entry)?;
    }
    check_endpoint_names(&entries)?;

    let mut on = Vec::new();
    let mut off = Vec::new();
    for entry in entries {
        match off_reason(&entry) {
            Some(reason) => off.push(OffEntry { entry, reason }),
            None => on.push(entry),
        }
    }
    let served = match on.len() {
        0 => {
            let reasons: Vec<&str> = off.iter().map(|entry| entry.reason.as_str()).collect();
            return Err(Rejection::new(format!(
                "the connection has no entry that the host serves: {}",
                reasons.join("; ")
            )));
        }
        1 => on.remove(0),
        _ => return Err(Rejection::new(MORE_THAN_ONE_ENTRY)),
    };

    if host == HostKind::Direct
        && served.description.worker.enable_kv_routing
        && has_pushed(&served)
    {
        return Err(Rejection::new(PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST));
    }
    Ok(Accepted { served, off })
}

/// True if the entry has a KV event source that the plugin pushes.
pub(super) fn has_pushed(entry: &Entry) -> bool {
    entry
        .kv_events
        .iter()
        .any(|source| matches!(source, KvEventSource::Push { .. }))
}

/// The name of a payload in a sentence.
fn payload_name(payload: PayloadKind) -> &'static str {
    match payload {
        PayloadKind::Tokens => "tokens",
        PayloadKind::Frames => "frames",
        PayloadKind::Json => "JSON",
    }
}

/// Why the host does not serve the entry, or `None` if it serves it.
fn off_reason(entry: &Entry) -> Option<String> {
    match entry.serving.payload() {
        // The call wrapper sends one item in and reads a stream out. The router places a call
        // only on an entry that declares the shape of the call.
        PayloadKind::Tokens
            if !entry
                .description
                .shapes
                .serves(StreamShape::One, StreamShape::Many) =>
        {
            Some(NO_SHAPE_OF_THE_HOST.to_string())
        }
        PayloadKind::Tokens => None,
        payload => Some(format!(
            "the {} payload is {NOT_BUILT}",
            payload_name(payload)
        )),
    }
}

fn check_description(entry: &Entry) -> Result<(), Rejection> {
    let description = &entry.description;
    let endpoint = description.endpoint_name();
    let payload = entry.serving.payload();
    if description.served_name().is_none() {
        return Err(Rejection::new(format!(
            "the entry '{endpoint}' has no served name"
        )));
    }
    if description.shapes.is_empty() {
        return Err(Rejection::new(format!(
            "the entry '{endpoint}' has no shape"
        )));
    }
    // The tokens payload has each role. A frames or a JSON entry is one aggregated worker.
    if payload != PayloadKind::Tokens && description.role() != DisaggregationMode::Aggregated {
        return Err(Rejection::new(format!(
            "the entry '{endpoint}' has the role {}, which the {} payload does not have",
            description.role(),
            payload_name(payload)
        )));
    }
    let has_block_size = description
        .tokens
        .as_ref()
        .is_some_and(|tokens| tokens.kv_cache_block_size.is_some());
    if !entry.kv_events.is_empty() && !has_block_size {
        return Err(Rejection::new(format!(
            "the entry '{endpoint}' has KV event sources and no KV block size"
        )));
    }
    if payload == PayloadKind::Tokens
        && let Err(error) = validate_llm_model_input(description.worker.model_input)
    {
        return Err(Rejection::new(format!(
            "the entry '{endpoint}': {}",
            error.message()
        )));
    }
    Ok(())
}

fn check_endpoint_names(entries: &[Entry]) -> Result<(), Rejection> {
    let mut names = HashSet::new();
    for entry in entries {
        let name = entry.description.endpoint_name();
        if !names.insert(name) {
            return Err(Rejection::new(format!(
                "two entries have the endpoint name '{name}'"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use async_trait::async_trait;

    use super::*;
    use crate::ModelInput;
    use crate::connection::{
        CallContext, Description, EntryServing, Frames, ItemStream, Json, Payload, ReplyStream,
        Serving, Shapes, TokenDescription, Tokens,
    };
    use crate::error::{cannot_connect, worker_unavailable};
    use crate::testing::FakePlugin;
    use crate::worker::WorkerConfig;

    /// A serving object that takes no call. The checks read the entry only.
    struct NoCalls;

    #[async_trait]
    impl<P: Payload> Serving<P> for NoCalls {
        async fn call(
            &self,
            _head: P::Head,
            _input: ItemStream<P::In>,
            _ctx: CallContext,
        ) -> Result<(P::ReplyHead, ReplyStream<P::Out>), DynamoError> {
            Err(cannot_connect("the entry takes no call"))
        }
    }

    fn serving(payload: PayloadKind) -> EntryServing {
        match payload {
            PayloadKind::Tokens => {
                EntryServing::Tokens(Arc::new(NoCalls) as Arc<dyn Serving<Tokens>>)
            }
            PayloadKind::Frames => {
                EntryServing::Frames(Arc::new(NoCalls) as Arc<dyn Serving<Frames>>)
            }
            PayloadKind::Json => EntryServing::Json(Arc::new(NoCalls) as Arc<dyn Serving<Json>>),
        }
    }

    /// A valid entry with the endpoint name `endpoint`.
    fn entry(payload: PayloadKind, endpoint: &str) -> Entry {
        let worker = WorkerConfig {
            endpoint: endpoint.to_string(),
            ..WorkerConfig::default()
        };
        let mut description = Description::new("fake-model", worker);
        description.shapes = Shapes::ONE_IN_MANY_OUT;
        description.tokens = Some(TokenDescription {
            kv_cache_block_size: Some(16),
            ..TokenDescription::default()
        });
        Entry::new(description, serving(payload))
    }

    fn tokens_entry() -> Entry {
        entry(PayloadKind::Tokens, "generate")
    }

    fn zmq_source() -> KvEventSource {
        KvEventSource::Zmq {
            endpoint: "tcp://127.0.0.1:5557".to_string(),
            topic: String::new(),
            dp_rank: 0,
            image_token_id: None,
            heartbeat_timeout: None,
            idempotent_stores: false,
        }
    }

    fn pushed_source() -> KvEventSource {
        KvEventSource::Push {
            on_ready: Box::new(|_| Ok(())),
            dp_rank: 0,
        }
    }

    fn rejection(host: HostKind, entries: Vec<Entry>) -> String {
        match accept(host, entries) {
            Ok(_) => panic!("the host accepts the connection"),
            Err(rejection) => rejection.reason().to_string(),
        }
    }

    const HOSTS: [HostKind; 2] = [HostKind::Direct, HostKind::Sidecar];

    #[test]
    fn each_host_accepts_one_tokens_entry() {
        for host in HOSTS {
            let accepted = accept(host, vec![tokens_entry()]).unwrap();
            assert_eq!(accepted.served.description.endpoint_name(), "generate");
            assert!(accepted.off.is_empty());
        }
    }

    #[test]
    fn each_host_accepts_each_role_of_a_tokens_entry() {
        for role in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
            DisaggregationMode::Encode,
        ] {
            let mut entry = tokens_entry();
            entry.description.worker.disaggregation_mode = role;
            assert!(accept(HostKind::Sidecar, vec![entry]).is_ok(), "{role}");
        }
    }

    #[test]
    fn a_connection_with_no_entries_is_rejected() {
        for host in HOSTS {
            assert_eq!(
                rejection(host, Vec::new()),
                "a connection with no entries is not built on this branch"
            );
        }
    }

    #[test]
    fn an_entry_with_no_served_name_is_rejected() {
        let mut entry = tokens_entry();
        entry.description.model = String::new();
        assert_eq!(
            rejection(HostKind::Sidecar, vec![entry]),
            "the entry 'generate' has no served name"
        );
    }

    #[test]
    fn the_served_name_of_the_operator_makes_an_entry_with_no_model_valid() {
        let mut entry = tokens_entry();
        entry.description.model = String::new();
        entry.description.worker.served_model_name = Some("served".to_string());
        assert!(accept(HostKind::Sidecar, vec![entry]).is_ok());
    }

    #[test]
    fn an_entry_with_no_shape_is_rejected() {
        let mut entry = tokens_entry();
        entry.description.shapes = Shapes::default();
        assert_eq!(
            rejection(HostKind::Direct, vec![entry]),
            "the entry 'generate' has no shape"
        );
    }

    #[test]
    fn a_role_that_the_payload_does_not_have_is_rejected() {
        let mut frames = entry(PayloadKind::Frames, "frames");
        frames.description.worker.disaggregation_mode = DisaggregationMode::Prefill;
        assert_eq!(
            rejection(HostKind::Direct, vec![tokens_entry(), frames]),
            "the entry 'frames' has the role prefill, which the frames payload does not have"
        );

        let mut json = entry(PayloadKind::Json, "json");
        json.description.worker.disaggregation_mode = DisaggregationMode::Decode;
        assert_eq!(
            rejection(HostKind::Sidecar, vec![tokens_entry(), json]),
            "the entry 'json' has the role decode, which the JSON payload does not have"
        );
    }

    #[test]
    fn kv_event_sources_with_no_block_size_are_rejected() {
        let mut no_block_size = tokens_entry().with_kv_events(vec![zmq_source()]);
        no_block_size.description.tokens = Some(TokenDescription::default());
        assert_eq!(
            rejection(HostKind::Sidecar, vec![no_block_size]),
            "the entry 'generate' has KV event sources and no KV block size"
        );

        let mut no_token_facts = tokens_entry().with_kv_events(vec![zmq_source()]);
        no_token_facts.description.tokens = None;
        assert_eq!(
            rejection(HostKind::Direct, vec![no_token_facts]),
            "the entry 'generate' has KV event sources and no KV block size"
        );
    }

    #[test]
    fn kv_event_sources_with_a_block_size_are_accepted() {
        for host in HOSTS {
            let entry = tokens_entry().with_kv_events(vec![zmq_source()]);
            let accepted = accept(host, vec![entry]).unwrap();
            assert_eq!(accepted.served.kv_events.len(), 1);
        }
    }

    #[test]
    fn a_tokens_entry_whose_model_input_is_not_tokens_is_rejected() {
        for input in [ModelInput::Text, ModelInput::Tensor] {
            let mut entry = tokens_entry();
            entry.description.worker.model_input = input;
            let reason = rejection(HostKind::Sidecar, vec![entry]);
            assert!(reason.starts_with("the entry 'generate': "), "{reason}");
            assert!(reason.contains("requires ModelInput::Tokens"), "{reason}");
            assert!(reason.contains(input.as_str()), "{reason}");
        }
    }

    #[test]
    fn two_entries_with_the_same_endpoint_name_are_rejected() {
        let entries = vec![tokens_entry(), entry(PayloadKind::Json, "generate")];
        assert_eq!(
            rejection(HostKind::Sidecar, entries),
            "two entries have the endpoint name 'generate'"
        );
    }

    #[test]
    fn an_entry_with_the_frames_or_the_json_payload_is_off() {
        for host in HOSTS {
            let entries = vec![
                entry(PayloadKind::Frames, "frames"),
                tokens_entry(),
                entry(PayloadKind::Json, "json"),
            ];
            let accepted = accept(host, entries).unwrap();

            assert_eq!(accepted.served.description.endpoint_name(), "generate");
            let off: Vec<(&str, &str)> = accepted
                .off
                .iter()
                .map(|off| (off.entry.description.endpoint_name(), off.reason.as_str()))
                .collect();
            assert_eq!(
                off,
                [
                    ("frames", "the frames payload is not built on this branch"),
                    ("json", "the JSON payload is not built on this branch"),
                ]
            );
        }
    }

    // The hosts send calls with one item in and a stream out. An entry that declares other
    // shapes only gets no call: it is off, and a connection with no other entry is rejected.
    #[test]
    fn a_tokens_entry_with_no_one_in_many_out_shape_is_off() {
        let many_in_only = Shapes {
            one_in: false,
            many_in: true,
            one_out: false,
            many_out: true,
        };
        let one_out_only = Shapes {
            one_in: true,
            many_in: false,
            one_out: true,
            many_out: false,
        };
        for host in HOSTS {
            for shapes in [many_in_only, one_out_only] {
                let mut other_shape = tokens_entry();
                other_shape.description.shapes = shapes;
                assert_eq!(
                    rejection(host, vec![other_shape]),
                    "the connection has no entry that the host serves: \
                     the entry does not declare one item in and many items out; \
                     other shapes are not built on this branch",
                    "{host} {shapes}"
                );

                let mut other_shape = entry(PayloadKind::Tokens, "other-shape");
                other_shape.description.shapes = shapes;
                let accepted = accept(host, vec![other_shape, tokens_entry()]).unwrap();
                assert_eq!(accepted.served.description.endpoint_name(), "generate");
                let off: Vec<(&str, &str)> = accepted
                    .off
                    .iter()
                    .map(|off| (off.entry.description.endpoint_name(), off.reason.as_str()))
                    .collect();
                assert_eq!(off, [("other-shape", NO_SHAPE_OF_THE_HOST)]);
            }

            // An entry that declares more shapes than the host uses is served.
            let mut each_shape = tokens_entry();
            each_shape.description.shapes = Shapes {
                one_in: true,
                many_in: true,
                one_out: true,
                many_out: true,
            };
            assert!(accept(host, vec![each_shape]).unwrap().off.is_empty());
        }
    }

    #[test]
    fn a_connection_with_no_entry_that_is_on_is_rejected() {
        let entries = vec![
            entry(PayloadKind::Frames, "frames"),
            entry(PayloadKind::Json, "json"),
        ];
        assert_eq!(
            rejection(HostKind::Direct, entries),
            "the connection has no entry that the host serves: \
             the frames payload is not built on this branch; \
             the JSON payload is not built on this branch"
        );
    }

    #[test]
    fn more_than_one_entry_that_is_on_is_rejected() {
        for host in HOSTS {
            let entries = vec![tokens_entry(), entry(PayloadKind::Tokens, "second")];
            assert_eq!(
                rejection(host, entries),
                "more than one entry for each engine is not built on this branch"
            );
        }
    }

    #[test]
    fn the_direct_host_rejects_a_pushed_kv_source_when_kv_routing_is_on() {
        let entry = tokens_entry().with_kv_events(vec![pushed_source()]);
        assert!(entry.description.worker.enable_kv_routing);
        assert_eq!(
            rejection(HostKind::Direct, vec![entry]),
            "KV events that the plugin pushes are not built on the direct host on this branch"
        );
    }

    #[test]
    fn the_direct_host_accepts_a_pushed_kv_source_when_kv_routing_is_off() {
        let mut entry = tokens_entry().with_kv_events(vec![pushed_source()]);
        entry.description.worker.enable_kv_routing = false;
        assert!(accept(HostKind::Direct, vec![entry]).is_ok());
    }

    #[test]
    fn the_sidecar_host_accepts_a_pushed_kv_source() {
        let entry = tokens_entry().with_kv_events(vec![pushed_source()]);
        let accepted = accept(HostKind::Sidecar, vec![entry]).unwrap();
        assert!(has_pushed(&accepted.served));
    }

    #[test]
    fn a_rejection_is_a_configuration_error_with_the_reason_as_its_message() {
        let rejection = accept(HostKind::Sidecar, Vec::new()).err().unwrap();
        assert_eq!(rejection.to_string(), NO_ENTRIES);

        let error = DynamoError::from(rejection);
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(error.message(), NO_ENTRIES);
        assert!(is_configuration_error(&error));
    }

    #[test]
    fn only_an_invalid_argument_is_a_configuration_error() {
        let top_level = DynamoError::builder()
            .error_type(ErrorType::InvalidArgument)
            .message("a wrong parameter")
            .build();
        assert!(is_configuration_error(&top_level));
        assert!(is_configuration_error(&invalid_argument(
            "a wrong parameter"
        )));

        assert!(!is_configuration_error(&cannot_connect(
            "the engine does not serve yet"
        )));
        assert!(!is_configuration_error(&worker_unavailable(
            "the engine is on hold"
        )));
    }

    #[test]
    fn a_host_refuses_a_plugin_that_does_not_list_its_kind() {
        let sidecar_only = FakePlugin::new().with_hosts([HostKind::Sidecar]);
        assert!(accept_plugin(&sidecar_only, HostKind::Sidecar).is_ok());
        assert_eq!(
            accept_plugin(&sidecar_only, HostKind::Direct)
                .unwrap_err()
                .reason(),
            "the plugin does not support the direct host"
        );

        let each_host = FakePlugin::new();
        for host in HOSTS {
            assert!(accept_plugin(&each_host, host).is_ok());
        }
    }
}
