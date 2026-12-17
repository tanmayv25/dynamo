// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The entry of a connection: one model on one payload, and the data that the host reads.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dynamo_model_card::tensor_model::TensorModelConfig;
use futures::stream::BoxStream;
use tokio::sync::watch;

use super::payload::{Frame, FrameHead, Frames, Json, JsonHead, TokenHead, TokenInput, Tokens};
use super::serving::Serving;
use crate::disagg::DisaggregationMode;
use crate::error::DynamoError;
use crate::kv_publisher::KvEventPublisher;
use crate::worker::WorkerConfig;

/// One model on one payload. A connection gives its entries from
/// [`entries`](super::EngineConnection::entries), and the host makes one model card for each.
///
/// The description and the serving object are necessary. Each other part is optional: an
/// engine gives only what it has. An absent part turns its function off, and the capability
/// report of the host says so. The host reads the parts one time, when it registers the
/// connection. It makes no more calls to learn what the engine can do.
#[non_exhaustive]
pub struct Entry {
    /// The data of the model card.
    pub description: Description,
    /// The serving object. The router calls it for each request that it places on the entry.
    pub serving: EntryServing,
    /// True while the engine takes new calls. `None` means always ready.
    ///
    /// The host follows the watch. False is a hold: the router places no new call on the
    /// entry, open calls continue and the model card stays. Placement starts when the value
    /// is true. An engine on hold refuses a call that still arrives with the error class
    /// worker unavailable (`ErrorType::WorkerUnavailable`). If the sender is dropped, the last
    /// value stays.
    ///
    /// A hold says that the engine cannot take new work now, but that what `connect` reported
    /// is still true. If that can be stale, resolve
    /// [`lost`](super::EngineConnection::lost) instead.
    pub readiness: Option<watch::Receiver<bool>>,
    /// The LoRA adapters that the engine has now. The host follows the watch and publishes
    /// one model card for each adapter, under the entry. A change of the list stops no call.
    ///
    /// No host of this crate reads this part yet: the capability report gives it as
    /// `off: not built on this branch`.
    pub loras: Option<watch::Receiver<Vec<LoraAdapter>>>,
    /// Where the KV events of the entry come from: one source for each data-parallel rank.
    /// Empty turns KV-aware routing off for the entry. The host rejects a connection whose
    /// entry has a source and no [`kv_cache_block_size`](TokenDescription::kv_cache_block_size).
    pub kv_events: Vec<KvEventSource>,
    /// The load that the engine reports. With `None` the host counts the calls in flight.
    ///
    /// No host of this crate reads this part yet: the capability report gives it as
    /// `off: not built on this branch`, and the host counts the calls in flight.
    pub load: Option<LoadSource>,
    /// The controls and the updates of the engine. The host serves a route for each.
    ///
    /// No host of this crate reads this part yet: the capability report gives it as
    /// `off: not built on this branch`.
    pub controls: Option<Controls>,
    /// One call that the host sends when the entry has no traffic, to see that it still
    /// answers.
    ///
    /// No host of this crate reads this part yet: the capability report gives it as
    /// `off: not built on this branch`. The sidecar host sends the canary of the operator
    /// (`DYN_HEALTH_CHECK_PAYLOAD`) if its health check is on and the operator set one.
    pub canary: Option<Canary>,
}

impl Entry {
    /// An entry with the two necessary parts and no optional part.
    pub fn new(description: Description, serving: EntryServing) -> Self {
        Self {
            description,
            serving,
            readiness: None,
            loras: None,
            kv_events: Vec::new(),
            load: None,
            controls: None,
            canary: None,
        }
    }

    /// Set the readiness signal. See [`Entry::readiness`].
    pub fn with_readiness(mut self, readiness: watch::Receiver<bool>) -> Self {
        self.readiness = Some(readiness);
        self
    }

    /// Set the list of LoRA adapters. See [`Entry::loras`].
    pub fn with_loras(mut self, loras: watch::Receiver<Vec<LoraAdapter>>) -> Self {
        self.loras = Some(loras);
        self
    }

    /// Set the KV event sources. See [`Entry::kv_events`].
    pub fn with_kv_events(mut self, kv_events: Vec<KvEventSource>) -> Self {
        self.kv_events = kv_events;
        self
    }

    /// Set the load source. See [`Entry::load`].
    pub fn with_load(mut self, load: LoadSource) -> Self {
        self.load = Some(load);
        self
    }

    /// Set the controls. See [`Entry::controls`].
    pub fn with_controls(mut self, controls: Controls) -> Self {
        self.controls = Some(controls);
        self
    }

    /// Set the canary. See [`Entry::canary`].
    pub fn with_canary(mut self, canary: Canary) -> Self {
        self.canary = Some(canary);
        self
    }
}

/// The serving object of an entry: one of the three payloads.
///
/// A host that does not serve the payload of an entry turns that entry off and serves the
/// other entries of the connection. Its capability report gives the reason.
#[derive(Clone)]
pub enum EntryServing {
    /// Dynamo reads the token IDs.
    Tokens(Arc<dyn Serving<Tokens>>),
    /// Dynamo forwards HTTP or WebSocket frames.
    Frames(Arc<dyn Serving<Frames>>),
    /// JSON values; a typed endpoint of the frontend reads them.
    Json(Arc<dyn Serving<Json>>),
}

impl EntryServing {
    /// The payload of the serving object.
    pub fn payload(&self) -> PayloadKind {
        match self {
            EntryServing::Tokens(_) => PayloadKind::Tokens,
            EntryServing::Frames(_) => PayloadKind::Frames,
            EntryServing::Json(_) => PayloadKind::Json,
        }
    }
}

/// The name of a payload, for the capability report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadKind {
    /// Prints as `tokens`.
    Tokens,
    /// Prints as `frames`.
    Frames,
    /// Prints as `json`.
    Json,
}

impl std::fmt::Display for PayloadKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            PayloadKind::Tokens => "tokens",
            PayloadKind::Frames => "frames",
            PayloadKind::Json => "json",
        })
    }
}

/// What an entry serves: the data of its model card. A plugin fills it in `connect` from what
/// the engine reports, and it is true for the life of the connection.
///
/// The host rejects a connection that has an entry with a description that is not valid: no
/// served name, a role that its payload does not have, no shape, or KV event sources with no
/// KV block size. Two entries of one connection have different endpoint names.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Description {
    /// The model id, for example the name of a Hugging Face repository.
    pub model: String,
    /// The name that clients use, as the engine reports it. A name that the operator set
    /// (`worker.served_model_name`) goes before it. With neither, the served name is `model`.
    /// [`served_name`](Self::served_name) gives the result.
    pub served_model_name: Option<String>,
    /// More names that clients can use for the model.
    pub model_aliases: Vec<String>,
    /// Facts of the engine that go into the runtime data of the model card as they are.
    pub runtime_data: HashMap<String, serde_json::Value>,
    /// The worker settings of the target ([`EngineTarget::worker`](super::EngineTarget)),
    /// with the facts of the engine filled in. They give the endpoint name and the endpoint
    /// types, the role, the model input, the path of the model files, the parsers and the
    /// chat template.
    pub worker: WorkerConfig,
    /// The shapes that the entry serves. The default has no shape, and the host rejects it.
    pub shapes: Shapes,
    /// Which requests are release requests. A release request passes a full admission gate.
    pub release: ReleaseRule,
    /// The routing policy that the entry needs, if it needs one.
    pub routing_policy: Option<String>,
    /// The facts of a tokens entry. `None` gives no hint to the router.
    pub tokens: Option<TokenDescription>,
    /// The facts of a frames entry.
    pub frames: Option<FramesDescription>,
    /// The tensor model configuration of a JSON entry.
    pub tensor_model_config: Option<TensorModelConfig>,
}

impl Description {
    /// A description with the model id and the worker settings. Each other field is empty.
    /// Set [`shapes`](Self::shapes) and the facts of the payload before the entry is given.
    pub fn new(model: impl Into<String>, worker: WorkerConfig) -> Self {
        Self {
            model: model.into(),
            served_model_name: None,
            model_aliases: Vec::new(),
            runtime_data: HashMap::new(),
            worker,
            shapes: Shapes::default(),
            release: ReleaseRule::default(),
            routing_policy: None,
            tokens: None,
            frames: None,
            tensor_model_config: None,
        }
    }

    /// The served name of the entry: the name that clients use. It is the first one that is
    /// set: the name of the operator (`worker.served_model_name`), the name that the engine
    /// reports ([`served_model_name`](Self::served_model_name)), [`model`](Self::model).
    /// `None` if that name is empty: the entry has no served name, and the host rejects it.
    pub fn served_name(&self) -> Option<&str> {
        let name = self
            .worker
            .served_model_name
            .as_deref()
            .or(self.served_model_name.as_deref())
            .unwrap_or(&self.model);
        (!name.is_empty()).then_some(name)
    }

    /// The endpoint name of the entry. With the instance id it is the key of the entry.
    pub fn endpoint_name(&self) -> &str {
        &self.worker.endpoint
    }

    /// The role of the entry: aggregated, prefill, decode or encode.
    pub fn role(&self) -> DisaggregationMode {
        self.worker.disaggregation_mode
    }
}

/// The facts of a tokens entry. A field that is `None` is not advertised: the router then uses
/// its defaults.
#[derive(Clone, Debug, Default)]
pub struct TokenDescription {
    /// The longest context that the engine takes, in tokens.
    pub context_length: Option<u32>,
    /// The size of one KV cache block, in tokens. KV-aware routing needs it. `None` means that
    /// the engine has no KV cache in blocks.
    pub kv_cache_block_size: Option<u32>,
    /// The number of KV cache blocks of the engine.
    pub total_kv_blocks: Option<u64>,
    /// The most sequences that the engine runs at the same time.
    pub max_num_seqs: Option<u64>,
    /// The most tokens that the engine processes in one batched step.
    pub max_num_batched_tokens: Option<u64>,
    /// The most LoRA adapters that the engine keeps on the GPU.
    pub max_gpu_lora_count: Option<u32>,
    /// The number of data-parallel ranks of the entry. `None` means 1.
    pub data_parallel_size: Option<u32>,
    /// The first data-parallel rank of the entry. `None` means 0. The router lists the load
    /// of the ranks `[start, start + size)`.
    pub data_parallel_start_rank: Option<u32>,
    /// The KV events of the engine have bigram keys (Eagle speculative decoding). The router
    /// then hashes a prompt in the same way.
    pub enable_eagle: bool,
    /// The host of the bootstrap address that a prefill entry gives to its decode peer. An
    /// engine that makes the KV transfer handshake itself leaves it `None`.
    pub bootstrap_host: Option<String>,
    /// The port of the bootstrap address. See `bootstrap_host`.
    pub bootstrap_port: Option<u16>,
}

/// The facts of a frames entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FramesDescription {
    /// The routes of the engine that Dynamo serves.
    pub operations: Vec<Operation>,
    /// The names of the request headers that the frontend forwards to the engine.
    pub forwarded_headers: Vec<String>,
}

/// One route of an engine that Dynamo serves: a verb and a path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operation {
    /// The HTTP verb, for example `POST`.
    pub verb: String,
    /// The path of the route.
    pub path: String,
    /// How the frontend finds the model of a call of this route. The host rejects a
    /// connection whose rule differs from the rule of a registered entry for the same route.
    pub model_rule: Option<String>,
    /// The route keeps state in the engine. The calls of one session then go to one replica.
    pub stateful: bool,
}

/// How many items one direction of a call has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamShape {
    /// The direction has one item.
    One,
    /// The direction has a stream of items.
    Many,
}

/// The shapes that an entry serves: one item in or many, one item out or many.
///
/// An entry declares only the shapes that its engine can serve. The router selects only among
/// the entries that have the shape of the call. A payload does not set the shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shapes {
    /// The entry takes a call with one item in.
    pub one_in: bool,
    /// The entry takes a call with many items in.
    pub many_in: bool,
    /// The entry gives a reply with one item out.
    pub one_out: bool,
    /// The entry gives a reply with many items out.
    pub many_out: bool,
}

impl Shapes {
    /// One item in and a stream out: a chat or a completions call on the tokens payload. An
    /// entry with the role encode declares it too: its stream out has one item, the encoder
    /// result.
    pub const ONE_IN_MANY_OUT: Shapes = Shapes {
        one_in: true,
        many_in: false,
        one_out: false,
        many_out: true,
    };

    /// True if no direction in or no direction out is set. The host rejects such an entry.
    pub fn is_empty(&self) -> bool {
        !(self.one_in || self.many_in) || !(self.one_out || self.many_out)
    }

    /// True if the entry serves a call with this shape in and this shape out.
    pub fn serves(&self, input: StreamShape, output: StreamShape) -> bool {
        let takes = match input {
            StreamShape::One => self.one_in,
            StreamShape::Many => self.many_in,
        };
        let gives = match output {
            StreamShape::One => self.one_out,
            StreamShape::Many => self.many_out,
        };
        takes && gives
    }
}

/// Prints the shapes that are set, for example `one-in, many-out`, or `none`.
impl std::fmt::Display for Shapes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = [
            (self.one_in, "one-in"),
            (self.many_in, "many-in"),
            (self.one_out, "one-out"),
            (self.many_out, "many-out"),
        ];
        let mut first = true;
        for (_, name) in names.iter().filter(|(set, _)| *set) {
            if !first {
                formatter.write_str(", ")?;
            }
            formatter.write_str(name)?;
            first = false;
        }
        if first {
            formatter.write_str("none")?;
        }
        Ok(())
    }
}

/// Which requests of an entry are release requests. A release request has no input for the
/// model: it releases a resource of the engine. So the host lets it pass a full admission gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReleaseRule {
    /// The entry has no release request.
    #[default]
    None,
    /// A request that releases an encoder result: an item in with the release mark
    /// ([`TokenInput::release`]). For an entry with the role encode.
    EncoderResult,
}

/// The wire key of the probe mark. A canary request has it with the value `true`. The host
/// reads it and sets [`CallContext::is_probe`](super::CallContext::is_probe).
pub const HEALTH_CHECK_KEY: &str = "_HEALTH_CHECK";

/// One call that the host sends when the entry has no traffic: the head and the items in. The
/// host sends it through [`Serving::call`] with the probe mark in the context
/// ([`CallContext::is_probe`](super::CallContext::is_probe)).
#[derive(Clone)]
#[allow(clippy::large_enum_variant)] // Made one time for an entry; it is on no request path.
pub enum Canary {
    /// For a tokens entry. Make the two parts with [`TokenHead::split`].
    Tokens {
        /// The head of the call.
        head: TokenHead,
        /// The one item in.
        input: TokenInput,
    },
    /// For a frames entry.
    Frames {
        /// The head of the call.
        head: FrameHead,
        /// The frames in, in order.
        input: Vec<Frame>,
    },
    /// For a JSON entry.
    Json {
        /// The head of the call.
        head: JsonHead,
        /// The values in, in order.
        input: Vec<serde_json::Value>,
    },
}

/// A LoRA adapter that the engine has now.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraAdapter {
    /// The name of the adapter. Clients use it as the model name.
    pub name: String,
    /// The data of the model card of the adapter.
    pub card: HashMap<String, serde_json::Value>,
}

/// The host calls it one time with its publisher of KV events. The plugin keeps the publisher
/// and calls `publish` on it for each event of the engine.
pub type OnPublisherReady =
    Box<dyn FnOnce(Arc<KvEventPublisher>) -> Result<(), DynamoError> + Send + 'static>;

/// Where the KV events of one data-parallel rank come from. The host makes one publisher for
/// each source and gives the events to the router.
pub enum KvEventSource {
    /// The engine publishes the events on a ZMQ socket. The host subscribes to it.
    Zmq {
        /// The address of the socket.
        endpoint: String,
        /// The ZMQ topic of the events.
        topic: String,
        /// The rank that the socket publishes for.
        dp_rank: u32,
        /// The image placeholder token of the model. The host uses it to make the events of
        /// a prompt with media equal to what the router hashes.
        image_token_id: Option<u32>,
        /// The longest time with no message from the socket. After it the host clears what it
        /// knows of the blocks of the rank; it does the same at a gap in the event sequence.
        /// `None` sets no limit.
        heartbeat_timeout: Option<Duration>,
        /// The engine sends one remove for a block, however many times it stored the block.
        /// See [`crate::kv_publisher::KvEventSourceConfig::Zmq`].
        idempotent_stores: bool,
    },
    /// The plugin pushes the events, for an engine whose event API has no socket.
    Push {
        /// Gets the publisher of the host, one time.
        on_ready: OnPublisherReady,
        /// The rank that the plugin publishes for.
        dp_rank: u32,
    },
}

impl KvEventSource {
    /// The data-parallel rank of the source.
    pub fn dp_rank(&self) -> u32 {
        match self {
            KvEventSource::Zmq { dp_rank, .. } | KvEventSource::Push { dp_rank, .. } => *dp_rank,
        }
    }
}

/// The load of one data-parallel rank at one time. The KV router scores a replica on
/// `kv_used_blocks`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComponentSnapshot {
    /// The KV blocks that the requests in flight use.
    pub kv_used_blocks: u64,
    /// The KV blocks of the rank.
    pub kv_total_blocks: u64,
    /// The used part of the cache, from 0.0 to 1.0.
    pub gpu_cache_usage: f32,
    /// The hit rate of the prefix cache, from 0.0 to 1.0. `None` means that the engine did
    /// not measure it. That is different from a measured rate of 0.0.
    pub kv_cache_hit_rate: Option<f32>,
    /// The rank of the snapshot.
    pub dp_rank: u32,
}

/// The load values of an engine, as the plugin pushes them.
pub type LoadStream = BoxStream<'static, ComponentSnapshot>;

/// Gives the metrics of the engine in the Prometheus text format.
pub type MetricsText = Arc<dyn Fn() -> String + Send + Sync + 'static>;

/// The load that an engine reports. With no load source the host counts the calls in flight.
pub struct LoadSource {
    /// The data-parallel ranks that the stream has values for. They do not change for the
    /// life of the connection.
    pub dp_ranks: Vec<u32>,
    /// One value each time the load of a rank changes. The plugin pushes; the host reads.
    pub values: LoadStream,
    /// The metrics text of the engine, if it has one. The host adds it to its own metrics.
    pub metrics_text: Option<MetricsText>,
}

/// What the host does around a control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ControlKind {
    /// The engine stops serving: a pause, a sleep, a memory release. The host holds each
    /// entry of the engine before it applies the control.
    HoldBefore,
    /// The engine serves again: a resume, a wake. The host ends the hold after the control,
    /// when the engine serves.
    ResumeAfter,
    /// The control does not change what the engine serves. The host only applies it.
    Plain,
}

impl std::fmt::Display for ControlKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            ControlKind::HoldBefore => "hold-before",
            ControlKind::ResumeAfter => "resume-after",
            ControlKind::Plain => "plain",
        })
    }
}

/// One control of an engine: its name and what the host does around it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlInfo {
    /// The name of the control. It is a part of its route.
    pub name: String,
    /// What the host does before and after the control.
    pub kind: ControlKind,
}

/// Runs the controls and the updates of an engine. The host calls it from its control routes.
#[async_trait]
pub trait ControlHandler: Send + Sync + 'static {
    /// Check the body of the control `name`. It must not change the engine. The host calls it
    /// before it holds an entry, so that a bad request starts no hold.
    async fn validate(&self, name: &str, body: &serde_json::Value) -> Result<(), DynamoError>;

    /// Run the control `name`. The host gives the result to the caller of the route.
    async fn apply(
        &self,
        name: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError>;

    /// Run the update `name`. An update changes something that the engine manages, for example
    /// its adapters. It does not change if the engine serves, so the host holds no entry.
    async fn update(
        &self,
        name: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError>;
}

/// The controls and the updates of an engine. The host owns the order: before a
/// [`HoldBefore`](ControlKind::HoldBefore) control it holds each entry of the engine, and after
/// a [`ResumeAfter`](ControlKind::ResumeAfter) control it ends the hold when the engine serves.
#[derive(Clone)]
pub struct Controls {
    /// The controls, each with its kind.
    pub controls: Vec<ControlInfo>,
    /// The names of the updates.
    pub updates: Vec<String>,
    /// Runs them.
    pub handler: Arc<dyn ControlHandler>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connection::{CallContext, ItemStream, Payload, ReplyStream};
    use crate::error::invalid_argument;

    /// Refuses each call, on each payload.
    struct Refuses;

    #[async_trait]
    impl<P: Payload> Serving<P> for Refuses {
        async fn call(
            &self,
            _head: P::Head,
            _input: ItemStream<P::In>,
            _ctx: CallContext,
        ) -> Result<(P::ReplyHead, ReplyStream<P::Out>), DynamoError> {
            Err(invalid_argument("not served in this test"))
        }
    }

    #[async_trait]
    impl ControlHandler for Refuses {
        async fn validate(&self, _: &str, _: &serde_json::Value) -> Result<(), DynamoError> {
            Ok(())
        }

        async fn apply(
            &self,
            _: &str,
            _: serde_json::Value,
        ) -> Result<serde_json::Value, DynamoError> {
            Err(invalid_argument("not served in this test"))
        }

        async fn update(
            &self,
            _: &str,
            _: serde_json::Value,
        ) -> Result<serde_json::Value, DynamoError> {
            Err(invalid_argument("not served in this test"))
        }
    }

    fn description() -> Description {
        Description::new("model", WorkerConfig::default())
    }

    fn zmq_source(dp_rank: u32) -> KvEventSource {
        KvEventSource::Zmq {
            endpoint: "tcp://127.0.0.1:5557".to_string(),
            topic: String::new(),
            dp_rank,
            image_token_id: None,
            heartbeat_timeout: None,
            idempotent_stores: false,
        }
    }

    #[test]
    fn a_new_entry_has_no_optional_part() {
        let entry = Entry::new(description(), EntryServing::Tokens(Arc::new(Refuses)));
        assert!(entry.readiness.is_none());
        assert!(entry.loras.is_none());
        assert!(entry.kv_events.is_empty());
        assert!(entry.load.is_none());
        assert!(entry.controls.is_none());
        assert!(entry.canary.is_none());
    }

    #[test]
    fn an_entry_keeps_each_optional_part_that_it_gets() {
        let (_ready, readiness) = watch::channel(false);
        let (_adapters, loras) = watch::channel(vec![LoraAdapter {
            name: "adapter".to_string(),
            card: HashMap::new(),
        }]);
        let entry = Entry::new(description(), EntryServing::Json(Arc::new(Refuses)))
            .with_readiness(readiness)
            .with_loras(loras)
            .with_kv_events(vec![zmq_source(0), zmq_source(1)])
            .with_load(LoadSource {
                dp_ranks: vec![0, 1],
                values: Box::pin(futures::stream::empty()),
                metrics_text: Some(Arc::new(|| "engine_up 1\n".to_string())),
            })
            .with_controls(Controls {
                controls: vec![ControlInfo {
                    name: "sleep".to_string(),
                    kind: ControlKind::HoldBefore,
                }],
                updates: vec!["weights".to_string()],
                handler: Arc::new(Refuses),
            })
            .with_canary(Canary::Json {
                head: JsonHead {
                    model: "model".to_string(),
                },
                input: vec![serde_json::json!({})],
            });

        assert!(!*entry.readiness.unwrap().borrow());
        assert_eq!(entry.loras.unwrap().borrow()[0].name, "adapter");
        assert_eq!(entry.kv_events.len(), 2);
        let load = entry.load.unwrap();
        assert_eq!(load.dp_ranks, vec![0, 1]);
        assert_eq!(load.metrics_text.unwrap()(), "engine_up 1\n");
        let controls = entry.controls.unwrap();
        assert_eq!(controls.controls[0].kind, ControlKind::HoldBefore);
        assert_eq!(controls.updates, vec!["weights".to_string()]);
        assert!(matches!(entry.canary, Some(Canary::Json { .. })));
    }

    #[test]
    fn an_entry_serving_names_its_payload() {
        let tokens = EntryServing::Tokens(Arc::new(Refuses));
        let frames = EntryServing::Frames(Arc::new(Refuses));
        let json = EntryServing::Json(Arc::new(Refuses));
        assert_eq!(tokens.payload(), PayloadKind::Tokens);
        assert_eq!(frames.payload(), PayloadKind::Frames);
        assert_eq!(json.payload(), PayloadKind::Json);
        assert_eq!(tokens.payload().to_string(), "tokens");
        assert_eq!(frames.payload().to_string(), "frames");
        assert_eq!(json.payload().to_string(), "json");
    }

    #[test]
    fn shapes_are_empty_until_a_direction_in_and_a_direction_out_are_set() {
        assert!(Shapes::default().is_empty());
        assert!(description().shapes.is_empty());
        let only_in = Shapes {
            one_in: true,
            ..Shapes::default()
        };
        assert!(only_in.is_empty());
        let only_out = Shapes {
            many_out: true,
            ..Shapes::default()
        };
        assert!(only_out.is_empty());

        let chat = Shapes::ONE_IN_MANY_OUT;
        assert!(!chat.is_empty());
        assert!(chat.serves(StreamShape::One, StreamShape::Many));
        assert!(!chat.serves(StreamShape::Many, StreamShape::Many));
        assert!(!chat.serves(StreamShape::One, StreamShape::One));
    }

    #[test]
    fn shapes_print_each_direction_that_is_set() {
        assert_eq!(Shapes::ONE_IN_MANY_OUT.to_string(), "one-in, many-out");
        assert_eq!(Shapes::default().to_string(), "none");
        let all = Shapes {
            one_in: true,
            many_in: true,
            one_out: true,
            many_out: true,
        };
        assert_eq!(all.to_string(), "one-in, many-in, one-out, many-out");
    }

    #[test]
    fn a_description_reads_the_endpoint_and_the_role_from_the_worker_settings() {
        let description = Description::new(
            "model",
            WorkerConfig {
                endpoint: "encode".to_string(),
                disaggregation_mode: DisaggregationMode::Encode,
                ..WorkerConfig::default()
            },
        );
        assert_eq!(description.endpoint_name(), "encode");
        assert_eq!(description.role(), DisaggregationMode::Encode);
        assert_eq!(description.model, "model");
        assert_eq!(description.release, ReleaseRule::None);
        assert!(description.tokens.is_none());
    }

    #[test]
    fn the_served_name_is_the_name_of_the_operator_then_of_the_engine_then_the_model() {
        let mut description = description();
        assert_eq!(description.served_name(), Some("model"));

        description.served_model_name = Some("engine-name".to_string());
        assert_eq!(description.served_name(), Some("engine-name"));

        description.worker.served_model_name = Some("operator-name".to_string());
        assert_eq!(description.served_name(), Some("operator-name"));

        // An empty name is no served name. A name that is set and empty hides the next one.
        description.worker.served_model_name = Some(String::new());
        assert_eq!(description.served_name(), None);
        let no_model = Description::new("", WorkerConfig::default());
        assert_eq!(no_model.served_name(), None);
    }

    #[test]
    fn a_control_kind_prints_its_name() {
        assert_eq!(ControlKind::HoldBefore.to_string(), "hold-before");
        assert_eq!(ControlKind::ResumeAfter.to_string(), "resume-after");
        assert_eq!(ControlKind::Plain.to_string(), "plain");
    }

    #[test]
    fn a_kv_event_source_gives_its_rank() {
        assert_eq!(zmq_source(3).dp_rank(), 3);
        let pushed = KvEventSource::Push {
            on_ready: Box::new(|_publisher| Ok(())),
            dp_rank: 5,
        };
        assert_eq!(pushed.dp_rank(), 5);
    }
}
