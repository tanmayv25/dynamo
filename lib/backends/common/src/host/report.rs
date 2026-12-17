// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The capability report: what a host does with one entry.
//!
//! The host makes one report for each entry each time it registers a connection, and writes it
//! to its log as one event with the message `capability report`. The report is the place where
//! an operator sees that a function is off. An entry that is off has a report too.

use super::NOT_BUILT;
use super::accept::{Accepted, OffEntry, PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST, has_pushed};
use crate::connection::{EngineTarget, Entry, HostKind, KvEventSource, PayloadKind, Shapes};
use crate::disagg::DisaggregationMode;
use crate::worker::operator_canary_runs;

/// A function or an entry in a report: on, or off with the reason. It prints as `on`,
/// `on: <note>` or `off: <reason>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnOff {
    /// On.
    On,
    /// On, with a note that says how.
    OnWith(String),
    /// Off, with the reason.
    Off(String),
}

impl OnOff {
    fn on_with(note: &str) -> Self {
        OnOff::OnWith(note.to_string())
    }

    fn off(reason: impl Into<String>) -> Self {
        OnOff::Off(reason.into())
    }

    /// `Off(not built on this branch)` if the entry has the part, and `Off(absent)` if not: the
    /// hosts of this branch read no optional part of this kind.
    fn part_not_built(present: bool, absent: &str) -> Self {
        OnOff::off(if present { NOT_BUILT } else { absent })
    }
}

impl std::fmt::Display for OnOff {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OnOff::On => formatter.write_str("on"),
            OnOff::OnWith(note) => write!(formatter, "on: {note}"),
            OnOff::Off(reason) => write!(formatter, "off: {reason}"),
        }
    }
}

/// One function of the host for an entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionRow {
    /// The key of the function in the report.
    pub key: &'static str,
    /// On, or off with the reason.
    pub state: OnOff,
}

/// What a host does with one entry of a connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityReport {
    /// The engine type, for example `sglang`.
    pub engine: String,
    /// The id of the replica.
    pub instance_id: u64,
    /// The host that made the report.
    pub host: HostKind,
    /// The endpoint name of the entry.
    pub endpoint: String,
    /// The served name of the entry.
    pub model: String,
    /// The payload of the entry.
    pub payload: PayloadKind,
    /// The role of the entry.
    pub role: DisaggregationMode,
    /// The shapes of the entry.
    pub shapes: Shapes,
    /// On if the host serves the entry.
    pub entry: OnOff,
    /// The functions of the host, in the order of the table of the design.
    pub functions: Vec<FunctionRow>,
    /// The operations in effect, for a frames entry: `<verb> <path>`.
    pub operations: Vec<String>,
    /// What the operator must know and no row says.
    pub warnings: Vec<String>,
}

impl CapabilityReport {
    /// The reports of a connection that the host accepted: the entry that it serves, then
    /// each entry that is off. `engine` is the engine type.
    pub fn for_connection(engine: &str, target: &EngineTarget, accepted: &Accepted) -> Vec<Self> {
        let served = Self::served(engine, target, &accepted.served);
        let off = accepted
            .off
            .iter()
            .map(|entry| Self::off(engine, target, entry));
        std::iter::once(served).chain(off).collect()
    }

    /// The report of an entry that the host serves.
    pub fn served(engine: &str, target: &EngineTarget, entry: &Entry) -> Self {
        Self::new(engine, target, entry, OnOff::On)
    }

    /// The report of an entry that is off.
    pub fn off(engine: &str, target: &EngineTarget, entry: &OffEntry) -> Self {
        Self::new(engine, target, &entry.entry, OnOff::off(&entry.reason))
    }

    fn new(engine: &str, target: &EngineTarget, entry: &Entry, state: OnOff) -> Self {
        let description = &entry.description;
        let operations = description
            .frames
            .iter()
            .flat_map(|frames| &frames.operations)
            .map(|operation| format!("{} {}", operation.verb, operation.path))
            .collect();
        Self {
            engine: engine.to_string(),
            instance_id: target.instance_id,
            host: target.host,
            endpoint: description.endpoint_name().to_string(),
            model: description.served_name().unwrap_or_default().to_string(),
            payload: entry.serving.payload(),
            role: description.role(),
            shapes: description.shapes,
            entry: state,
            functions: functions(target.host, operator_canary(target, entry), entry),
            operations,
            warnings: warnings(target.host, entry),
        }
    }

    /// The state of the function `key`, or `None` if the report has no such row.
    pub fn function(&self, key: &str) -> Option<&OnOff> {
        self.functions
            .iter()
            .find(|row| row.key == key)
            .map(|row| &row.state)
    }

    /// The functions as a JSON object, in the order of the rows.
    pub fn functions_json(&self) -> String {
        let rows: Vec<String> = self
            .functions
            .iter()
            .map(|row| {
                format!(
                    "{}:{}",
                    json_string(row.key),
                    json_string(&row.state.to_string())
                )
            })
            .collect();
        format!("{{{}}}", rows.join(","))
    }

    /// Write the report to the log of the host: one event for the entry.
    pub fn log(&self) {
        tracing::info!(
            engine = %self.engine,
            instance_id = self.instance_id,
            host = %self.host,
            endpoint = %self.endpoint,
            model = %self.model,
            payload = %self.payload,
            role = %self.role,
            shapes = %self.shapes,
            entry = %self.entry,
            functions = %self.functions_json(),
            operations = %json_list(&self.operations),
            warnings = %json_list(&self.warnings),
            "capability report"
        );
    }
}

fn json_string(text: &str) -> String {
    serde_json::Value::from(text).to_string()
}

fn json_list(items: &[String]) -> String {
    serde_json::Value::from(items).to_string()
}

/// True if the runtime of the host sends the canary of the operator to the entry. Only the
/// sidecar host has that canary: its target has the runtime handle.
fn operator_canary(target: &EngineTarget, entry: &Entry) -> bool {
    target.host == HostKind::Sidecar
        && target
            .runtime
            .as_ref()
            .is_some_and(|runtime| operator_canary_runs(runtime, &entry.description.worker))
}

/// The rows of the report: the functions of a host, in the order of the table "Functions for
/// each host" of the design. `operator_canary` says if the runtime of the host sends the
/// canary of the operator to the entry.
fn functions(host: HostKind, operator_canary: bool, entry: &Entry) -> Vec<FunctionRow> {
    let direct = host == HostKind::Direct;
    let row = |key, state| FunctionRow { key, state };
    vec![
        row("tokens_payload", OnOff::On),
        row("frames_payload", OnOff::off(NOT_BUILT)),
        row("json_payload", OnOff::off(NOT_BUILT)),
        row(
            "connect_again",
            OnOff::on_with(if direct {
                "in the process"
            } else {
                "by a restart of the process"
            }),
        ),
        row(
            "hold",
            if entry.readiness.is_some() {
                OnOff::On
            } else {
                OnOff::off("the entry has no readiness signal")
            },
        ),
        row("kv_events_zmq", kv_events_zmq(entry)),
        row("kv_events_pushed", kv_events_pushed(host, entry)),
        row(
            "load",
            OnOff::part_not_built(
                entry.load.is_some(),
                "the entry has no load source; the host counts the calls in flight",
            ),
        ),
        row(
            "canary",
            if operator_canary {
                OnOff::on_with("the payload of the operator")
            } else {
                OnOff::part_not_built(entry.canary.is_some(), "the entry has no canary")
            },
        ),
        row(
            "controls",
            OnOff::part_not_built(entry.controls.is_some(), "the entry has no controls"),
        ),
        row(
            "lora_cards",
            OnOff::part_not_built(entry.loras.is_some(), "the entry has no LoRA list"),
        ),
        row("lora_load_stock_vllm", OnOff::off(NOT_BUILT)),
        row(
            "admission_gate",
            if direct {
                OnOff::off("the direct host has no admission gate")
            } else {
                OnOff::On
            },
        ),
        row(
            "no_entries",
            OnOff::off(if direct {
                "the direct host rejects a connection with no entries"
            } else {
                NOT_BUILT
            }),
        ),
        row("drain", OnOff::on_with(drain(host, entry))),
        row(
            "shared_state",
            if direct {
                OnOff::off("each frontend has its own")
            } else {
                OnOff::on_with("for token requests")
            },
        ),
    ]
}

fn kv_events_zmq(entry: &Entry) -> OnOff {
    let has_zmq = entry
        .kv_events
        .iter()
        .any(|source| matches!(source, KvEventSource::Zmq { .. }));
    if entry.kv_events.is_empty() {
        OnOff::off("the entry has no KV event sources")
    } else if !has_zmq {
        OnOff::off("the entry has no ZMQ KV event source")
    } else if !entry.description.worker.enable_kv_routing {
        OnOff::off("KV routing is off")
    } else {
        OnOff::On
    }
}

fn kv_events_pushed(host: HostKind, entry: &Entry) -> OnOff {
    if !has_pushed(entry) {
        OnOff::off("the entry has no pushed KV event source")
    } else if !entry.description.worker.enable_kv_routing {
        OnOff::off("KV routing is off")
    } else if host == HostKind::Direct {
        OnOff::off(PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST)
    } else {
        OnOff::On
    }
}

/// What the drain of the host is when it stops.
fn drain(host: HostKind, entry: &Entry) -> &'static str {
    match host {
        HostKind::Direct => "the drain window of the HTTP service",
        HostKind::Sidecar if entry.description.role().is_prefill() => {
            "the grace period, and the drain of a prefill worker"
        }
        HostKind::Sidecar => "the grace period",
    }
}

fn warnings(host: HostKind, entry: &Entry) -> Vec<String> {
    let mut warnings = Vec::new();
    if entry.description.shapes.many_in {
        warnings.push(format!("many items in: {NOT_BUILT}"));
    }
    if host == HostKind::Direct && entry.readiness.is_some() {
        warnings.push("a held entry has no wake route on this branch".to_string());
    }
    warnings
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, OnceLock};

    use async_trait::async_trait;
    use tokio::sync::watch;

    use super::*;
    use crate::connection::{
        CallContext, Canary, ControlHandler, Controls, Description, EntryServing, Frames,
        FramesDescription, ItemStream, Json, LoadSource, Operation, Payload, ReplyStream, Serving,
        TokenDescription, TokenHead, Tokens,
    };
    use crate::error::{DynamoError, cannot_connect, invalid_argument};
    use crate::host::accept::accept;
    use crate::worker::WorkerConfig;

    /// A serving object that takes no call. The report reads the entry only.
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

    struct NoControls;

    #[async_trait]
    impl ControlHandler for NoControls {
        async fn validate(&self, name: &str, _body: &serde_json::Value) -> Result<(), DynamoError> {
            Err(invalid_argument(format!("no control '{name}'")))
        }

        async fn apply(
            &self,
            name: &str,
            _body: serde_json::Value,
        ) -> Result<serde_json::Value, DynamoError> {
            Err(invalid_argument(format!("no control '{name}'")))
        }

        async fn update(
            &self,
            name: &str,
            _body: serde_json::Value,
        ) -> Result<serde_json::Value, DynamoError> {
            Err(invalid_argument(format!("no update '{name}'")))
        }
    }

    fn description(endpoint: &str) -> Description {
        let worker = WorkerConfig {
            endpoint: endpoint.to_string(),
            ..WorkerConfig::default()
        };
        let mut description = Description::new("org/model", worker);
        description.served_model_name = Some("served-model".to_string());
        description.shapes = Shapes::ONE_IN_MANY_OUT;
        description.tokens = Some(TokenDescription {
            kv_cache_block_size: Some(16),
            ..TokenDescription::default()
        });
        description
    }

    fn tokens_entry() -> Entry {
        Entry::new(
            description("generate"),
            EntryServing::Tokens(Arc::new(NoCalls) as Arc<dyn Serving<Tokens>>),
        )
    }

    fn frames_entry() -> Entry {
        let mut description = description("frames");
        description.frames = Some(FramesDescription {
            operations: vec![Operation {
                verb: "POST".to_string(),
                path: "/v1/rerank".to_string(),
                model_rule: None,
                stateful: false,
            }],
            forwarded_headers: Vec::new(),
        });
        Entry::new(
            description,
            EntryServing::Frames(Arc::new(NoCalls) as Arc<dyn Serving<Frames>>),
        )
    }

    fn json_entry() -> Entry {
        Entry::new(
            description("json"),
            EntryServing::Json(Arc::new(NoCalls) as Arc<dyn Serving<Json>>),
        )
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

    fn target(host: HostKind) -> EngineTarget {
        EngineTarget::new("http://127.0.0.1:30001", host, WorkerConfig::default())
            .with_instance_id(7_735_431)
    }

    fn served(host: HostKind, entry: &Entry) -> CapabilityReport {
        CapabilityReport::served("sglang", &target(host), entry)
    }

    /// The rows of a report as `(key, text)`.
    fn rows(report: &CapabilityReport) -> Vec<(&'static str, String)> {
        report
            .functions
            .iter()
            .map(|row| (row.key, row.state.to_string()))
            .collect()
    }

    fn row(report: &CapabilityReport, key: &str) -> String {
        report
            .function(key)
            .unwrap_or_else(|| panic!("the report has no row '{key}'"))
            .to_string()
    }

    #[test]
    fn a_state_prints_on_or_off_with_the_reason() {
        assert_eq!(OnOff::On.to_string(), "on");
        assert_eq!(
            OnOff::on_with("in the process").to_string(),
            "on: in the process"
        );
        assert_eq!(
            OnOff::off(NOT_BUILT).to_string(),
            "off: not built on this branch"
        );
    }

    #[test]
    fn a_report_has_the_facts_of_the_engine_and_of_the_entry() {
        let report = served(HostKind::Direct, &tokens_entry());

        assert_eq!(report.engine, "sglang");
        assert_eq!(report.instance_id, 7_735_431);
        assert_eq!(report.host, HostKind::Direct);
        assert_eq!(report.endpoint, "generate");
        assert_eq!(report.model, "served-model");
        assert_eq!(report.payload, PayloadKind::Tokens);
        assert_eq!(report.role, DisaggregationMode::Aggregated);
        assert_eq!(report.shapes, Shapes::ONE_IN_MANY_OUT);
        assert_eq!(report.entry, OnOff::On);
        assert!(report.operations.is_empty());
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn the_model_of_a_report_is_the_served_name() {
        let mut entry = tokens_entry();
        entry.description.worker.served_model_name = Some("name-of-the-operator".to_string());
        assert_eq!(
            served(HostKind::Sidecar, &entry).model,
            "name-of-the-operator"
        );

        let mut entry = tokens_entry();
        entry.description.served_model_name = None;
        assert_eq!(served(HostKind::Sidecar, &entry).model, "org/model");
    }

    #[test]
    fn the_rows_of_the_direct_host_for_an_entry_with_zmq_kv_events() {
        let entry = tokens_entry().with_kv_events(vec![zmq_source()]);
        let report = served(HostKind::Direct, &entry);

        let expected = [
            ("tokens_payload", "on"),
            ("frames_payload", "off: not built on this branch"),
            ("json_payload", "off: not built on this branch"),
            ("connect_again", "on: in the process"),
            ("hold", "off: the entry has no readiness signal"),
            ("kv_events_zmq", "on"),
            (
                "kv_events_pushed",
                "off: the entry has no pushed KV event source",
            ),
            (
                "load",
                "off: the entry has no load source; the host counts the calls in flight",
            ),
            ("canary", "off: the entry has no canary"),
            ("controls", "off: the entry has no controls"),
            ("lora_cards", "off: the entry has no LoRA list"),
            ("lora_load_stock_vllm", "off: not built on this branch"),
            (
                "admission_gate",
                "off: the direct host has no admission gate",
            ),
            (
                "no_entries",
                "off: the direct host rejects a connection with no entries",
            ),
            ("drain", "on: the drain window of the HTTP service"),
            ("shared_state", "off: each frontend has its own"),
        ];
        let expected: Vec<(&str, String)> = expected
            .iter()
            .map(|(key, text)| (*key, text.to_string()))
            .collect();
        assert_eq!(rows(&report), expected);
    }

    #[test]
    fn the_rows_of_the_sidecar_host_that_differ_from_the_direct_host() {
        let report = served(HostKind::Sidecar, &tokens_entry());

        assert_eq!(
            row(&report, "connect_again"),
            "on: by a restart of the process"
        );
        assert_eq!(row(&report, "admission_gate"), "on");
        assert_eq!(row(&report, "no_entries"), "off: not built on this branch");
        assert_eq!(row(&report, "drain"), "on: the grace period");
        assert_eq!(row(&report, "shared_state"), "on: for token requests");
    }

    #[test]
    fn a_prefill_entry_on_the_sidecar_host_has_the_drain_of_a_prefill_worker() {
        let mut entry = tokens_entry();
        entry.description.worker.disaggregation_mode = DisaggregationMode::Prefill;

        let report = served(HostKind::Sidecar, &entry);
        assert_eq!(report.role, DisaggregationMode::Prefill);
        assert_eq!(
            row(&report, "drain"),
            "on: the grace period, and the drain of a prefill worker"
        );
        assert_eq!(
            row(&served(HostKind::Direct, &entry), "drain"),
            "on: the drain window of the HTTP service"
        );
    }

    #[test]
    fn the_hold_row_is_on_for_an_entry_with_a_readiness_signal() {
        let (_ready, readiness) = watch::channel(true);
        let entry = tokens_entry().with_readiness(readiness);

        let sidecar = served(HostKind::Sidecar, &entry);
        assert_eq!(row(&sidecar, "hold"), "on");
        assert!(sidecar.warnings.is_empty());

        let direct = served(HostKind::Direct, &entry);
        assert_eq!(row(&direct, "hold"), "on");
        assert_eq!(
            direct.warnings,
            ["a held entry has no wake route on this branch"]
        );
    }

    #[test]
    fn the_kv_event_rows_follow_the_sources_and_the_kv_routing_switch() {
        let none = served(HostKind::Sidecar, &tokens_entry());
        assert_eq!(
            row(&none, "kv_events_zmq"),
            "off: the entry has no KV event sources"
        );
        assert_eq!(
            row(&none, "kv_events_pushed"),
            "off: the entry has no pushed KV event source"
        );

        let pushed = tokens_entry().with_kv_events(vec![pushed_source()]);
        let report = served(HostKind::Sidecar, &pushed);
        assert_eq!(
            row(&report, "kv_events_zmq"),
            "off: the entry has no ZMQ KV event source"
        );
        assert_eq!(row(&report, "kv_events_pushed"), "on");
        assert_eq!(
            row(&served(HostKind::Direct, &pushed), "kv_events_pushed"),
            "off: KV events that the plugin pushes are not built on the direct host on this branch"
        );

        let mut routing_off = tokens_entry().with_kv_events(vec![zmq_source(), pushed_source()]);
        routing_off.description.worker.enable_kv_routing = false;
        for host in [HostKind::Direct, HostKind::Sidecar] {
            let report = served(host, &routing_off);
            assert_eq!(row(&report, "kv_events_zmq"), "off: KV routing is off");
            assert_eq!(row(&report, "kv_events_pushed"), "off: KV routing is off");
        }
    }

    #[test]
    fn an_optional_part_that_no_host_reads_is_not_built() {
        let (_loras, lora_list) = watch::channel(Vec::new());
        let (head, input) = TokenHead::split(crate::testing::request_with_max_tokens(
            "org/model",
            Some(1),
        ));
        let entry = tokens_entry()
            .with_load(LoadSource {
                dp_ranks: vec![0],
                values: Box::pin(futures::stream::empty()),
                metrics_text: None,
            })
            .with_canary(Canary::Tokens { head, input })
            .with_controls(Controls {
                controls: Vec::new(),
                updates: Vec::new(),
                handler: Arc::new(NoControls),
            })
            .with_loras(lora_list);

        for host in [HostKind::Direct, HostKind::Sidecar] {
            let report = served(host, &entry);
            for key in ["load", "canary", "controls", "lora_cards"] {
                assert_eq!(row(&report, key), "off: not built on this branch", "{key}");
            }
        }
    }

    // The canary of the operator is the one canary that a host of this branch sends. The
    // row is on when the runtime of the host sends it, also for an entry with a canary of
    // its own, which no host reads.
    #[test]
    fn the_canary_row_is_on_when_the_runtime_sends_the_canary_of_the_operator() {
        let canary_row = |operator_canary: bool, entry: &Entry| {
            functions(HostKind::Sidecar, operator_canary, entry)
                .into_iter()
                .find(|row| row.key == "canary")
                .expect("the canary row")
                .state
                .to_string()
        };
        let (head, input) = TokenHead::split(crate::testing::request_with_max_tokens(
            "org/model",
            Some(1),
        ));
        let with_canary = tokens_entry().with_canary(Canary::Tokens { head, input });

        for entry in [tokens_entry(), with_canary] {
            assert_eq!(canary_row(true, &entry), "on: the payload of the operator");
        }
        assert_eq!(
            canary_row(false, &tokens_entry()),
            "off: the entry has no canary"
        );

        // A target with no runtime handle has no canary of the operator: the direct host, and
        // each target of these tests.
        let mut entry = tokens_entry();
        entry.description.worker.health_check_payload = Some(serde_json::json!({"token_ids": [1]}));
        for host in [HostKind::Direct, HostKind::Sidecar] {
            assert!(!operator_canary(&target(host), &entry));
            assert_eq!(
                row(&served(host, &entry), "canary"),
                "off: the entry has no canary"
            );
        }
    }

    #[test]
    fn many_items_in_is_a_warning() {
        let mut entry = tokens_entry();
        entry.description.shapes.many_in = true;

        let report = served(HostKind::Sidecar, &entry);
        assert_eq!(report.warnings, ["many items in: not built on this branch"]);
    }

    #[test]
    fn an_entry_that_is_off_has_a_report_with_the_reason() {
        let entries = vec![tokens_entry(), frames_entry(), json_entry()];
        let accepted = accept(HostKind::Direct, entries).unwrap();

        let reports =
            CapabilityReport::for_connection("sglang", &target(HostKind::Direct), &accepted);

        let entries: Vec<(&str, PayloadKind, String)> = reports
            .iter()
            .map(|report| {
                (
                    report.endpoint.as_str(),
                    report.payload,
                    report.entry.to_string(),
                )
            })
            .collect();
        assert_eq!(
            entries,
            [
                ("generate", PayloadKind::Tokens, "on".to_string()),
                (
                    "frames",
                    PayloadKind::Frames,
                    "off: the frames payload is not built on this branch".to_string()
                ),
                (
                    "json",
                    PayloadKind::Json,
                    "off: the JSON payload is not built on this branch".to_string()
                ),
            ]
        );
        assert_eq!(reports[1].operations, ["POST /v1/rerank"]);
        assert_eq!(reports[1].functions.len(), 16);
    }

    #[test]
    fn the_functions_are_a_json_object_in_the_order_of_the_rows() {
        let report = served(HostKind::Direct, &tokens_entry());

        let json = report.functions_json();
        assert!(
            json.starts_with(
                r#"{"tokens_payload":"on","frames_payload":"off: not built on this branch","#
            ),
            "{json}"
        );
        assert!(
            json.ends_with(r#""shared_state":"off: each frontend has its own"}"#),
            "{json}"
        );
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.as_object().unwrap().len(), 16);
        assert_eq!(parsed["connect_again"], "on: in the process");
    }

    /// What `run` writes to the log at the level info and above.
    fn logged(run: impl FnOnce()) -> String {
        // A second dispatcher makes tracing ask each one if it wants an event. With one
        // dispatcher, a test of a different thread can turn the event of this test off.
        static IDLE_DISPATCHER: OnceLock<tracing::Dispatch> = OnceLock::new();
        IDLE_DISPATCHER
            .get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));

        #[derive(Clone, Default)]
        struct Captured(Arc<parking_lot::Mutex<Vec<u8>>>);

        impl std::io::Write for Captured {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let captured = Captured::default();
        let writer = captured.clone();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .finish();
        tracing::subscriber::with_default(subscriber, run);
        let bytes = captured.0.lock().clone();
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn the_log_has_one_event_for_the_entry() {
        let (_ready, readiness) = watch::channel(true);
        let entry = tokens_entry()
            .with_kv_events(vec![zmq_source()])
            .with_readiness(readiness);
        let report = served(HostKind::Direct, &entry);

        let output = logged(|| report.log());

        assert_eq!(output.lines().count(), 1, "{output}");
        for text in [
            "INFO",
            "capability report",
            "engine=sglang",
            "instance_id=7735431",
            "host=direct",
            "endpoint=generate",
            "model=served-model",
            "payload=tokens",
            "role=agg",
            "shapes=one-in, many-out",
            "entry=on",
            r#""kv_events_zmq":"on""#,
            r#""hold":"on""#,
            "operations=[]",
            r#"warnings=["a held entry has no wake route on this branch"]"#,
        ] {
            assert!(output.contains(text), "'{text}' is not in: {output}");
        }
        assert!(output.contains(&report.functions_json()), "{output}");
    }
}
