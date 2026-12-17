// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `Worker`: the sidecar host for one entry of an engine connection.
//!
//! The runner connects to the engine and runs the accept checks of the host. The `Worker` gets
//! the accepted [`Entry`] and the [`HostedConnection`] that the entry came from. It registers
//! the model, serves the endpoint, follows the readiness of the entry, and ends the
//! connection: with the stop sequence after a shutdown signal, with the loss sequence after
//! the connection reports its loss.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::local_model::runtime_config::{
    DisaggregatedEndpoint, ModelRuntimeConfig, StructuralTagConfig, TOPOLOGY_TAINT_PREFIX,
};
use dynamo_model_card::local_model::{LocalModel, LocalModelBuilder, update_model_taints};
use dynamo_model_card::media_config::{MediaDecoder, MediaFetcher};
use dynamo_model_card::model_type::{ModelInput, ModelType};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::config::HealthStatus;
use dynamo_runtime::engine_routes::EngineRouteCallback;
use dynamo_runtime::pipeline::network::Ingress;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::system_health::ReadinessHold;
use dynamo_runtime::telemetry::LifecycleOperationRole;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use tokio_util::sync::CancellationToken;

use crate::adapter::{EngineAdapter, JsonProbeAdapter};
use crate::admission_gate::{AdmissionEngine, WorkerAdmissionGate};
use crate::connection::{
    Description, Entry, EntryServing, KvEventSource, ReleaseRule, Serving, Tokens,
};
use crate::disagg::DisaggregationMode;
use crate::error::{BackendError, DynamoError, ErrorType};
use crate::first_token::FirstTokenSource;
use crate::host::NOT_BUILT;
use crate::host::hosted::{CloseOutcome, HostedConnection};
use crate::publisher::{PublisherHandles, setup_publishers};

/// Default grace-period in seconds between discovery unregister and engine drain.
/// Mirrors the Python `_DEFAULT_GRACE_PERIOD_SECS` constant.
const DEFAULT_GRACE_PERIOD_SECS: f64 = 5.0;

/// Environment variable name for overriding the grace-period.
/// Shared with the Python helper so a single env var controls both.
const GRACE_PERIOD_ENV: &str = "DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS";

/// Default drain budget: how long a prefill worker waits for its KV transfers
/// before the connection is closed. Capped at
/// `graceful_shutdown_timeout - CLEANUP_RESERVE_S`.
const DEFAULT_DRAIN_TIMEOUT_S: f64 = 30.0;
const DRAIN_TIMEOUT_ENV: &str = "DYN_PREFILL_DRAIN_TIMEOUT_S";
/// Budget reserved for the close of the connection so the drain wait can't
/// consume the whole graceful-shutdown deadline and trip the hard-exit that
/// skips the close.
const CLEANUP_RESERVE_S: f64 = 5.0;

/// Operator override for the health-check canary, mirrors the Python helper
/// in `lib/bindings/python/src/dynamo/health_check.py`.
const HEALTH_CHECK_PAYLOAD_ENV: &str = "DYN_HEALTH_CHECK_PAYLOAD";

/// Runtime-system route for replacing this worker's caller-managed model taints.
const MODEL_TAINT_UPDATE_ROUTE: &str = "update/model_taints";

/// Per-worker transport configuration. Explicit values take precedence over
/// environment defaults when the worker constructs its distributed runtime.
#[derive(clap::Args, Clone, Debug, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Discovery backend selector — e.g. `"etcd"`, `"kubernetes"`, `"file"`,
    /// `"mem"`. Maps to `DYN_DISCOVERY_BACKEND`.
    #[arg(long, env = "DYN_DISCOVERY_BACKEND", value_parser = ["kubernetes", "etcd", "file", "mem"])]
    pub discovery_backend: Option<String>,
    /// Request-plane transport — e.g. `"tcp"`, `"nats"`. Maps to `DYN_REQUEST_PLANE`.
    #[arg(long, env = "DYN_REQUEST_PLANE", value_parser = ["tcp", "nats"], ignore_case = true)]
    pub request_plane: Option<String>,
    /// Response transport. Frontend and workers must use the same value.
    /// Maps to `DYN_RESPONSE_PLANE`.
    #[arg(long, env = "DYN_RESPONSE_PLANE", value_parser = ["tcp", "quic", "velo"])]
    pub response_plane: Option<String>,
    /// Event-plane transport — `"nats"` or `"zmq"`. When `None` the runtime
    /// uses its default transport. Maps to `DYN_EVENT_PLANE`.
    #[arg(long, env = "DYN_EVENT_PLANE", value_parser = [
        clap::builder::PossibleValue::new("nats"),
        clap::builder::PossibleValue::new("zmq").alias(""),
    ])]
    pub event_plane: Option<String>,
}

impl RuntimeConfig {
    pub fn has_overrides(&self) -> bool {
        self.discovery_backend.is_some()
            || self.request_plane.is_some()
            || self.response_plane.is_some()
            || self.event_plane.is_some()
    }

    /// Resolve transport settings without changing the process environment.
    pub fn to_distributed_config(
        &self,
    ) -> anyhow::Result<dynamo_runtime::distributed::DistributedConfig> {
        use dynamo_runtime::pipeline::network::ResponsePlaneMode;

        let mut config =
            dynamo_runtime::distributed::DistributedConfig::from_settings_with_overrides(
                self.discovery_backend.as_deref(),
                self.request_plane.as_deref(),
                self.event_plane.as_deref(),
            )?;
        config.response_plane = match self.response_plane.as_deref() {
            Some("tcp") => Some(ResponsePlaneMode::Tcp),
            Some("quic") => Some(ResponsePlaneMode::Quic),
            Some("velo") => Some(ResponsePlaneMode::Velo),
            Some(value) => {
                anyhow::bail!("invalid response plane '{value}'; expected 'tcp', 'quic', or 'velo'")
            }
            None => None,
        };
        Ok(config)
    }

    /// Apply each set field to the corresponding environment variable.
    /// Unset fields leave the existing environment value untouched.
    pub fn apply_to_env(&self) {
        // SAFETY: set_var is unsafe in edition 2024 because it can race with
        // other threads reading the environment. We call it before any
        // runtime threads spawn, matching the convention used by
        // `dynamo-runtime` itself in DistributedConfig::from_settings.
        unsafe {
            self.apply_with(|key, value| std::env::set_var(key, value));
        }
    }

    fn apply_with(&self, mut set: impl FnMut(&str, &str)) {
        if let Some(ref value) = self.discovery_backend {
            set("DYN_DISCOVERY_BACKEND", value);
        }
        if let Some(ref value) = self.request_plane {
            set("DYN_REQUEST_PLANE", value);
        }
        if let Some(ref value) = self.response_plane {
            set("DYN_RESPONSE_PLANE", value);
        }
        if let Some(ref value) = self.event_plane {
            set("DYN_EVENT_PLANE", value);
        }
    }
}

/// Per-worker runtime configuration.
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    /// Dynamo namespace for discovery routing.
    pub namespace: String,
    /// Component name within the namespace.
    pub component: String,
    /// Endpoint name exposed by this worker (e.g. `"generate"`).
    pub endpoint: String,
    /// Optional KV-state event endpoint. When unset, KV state uses the serving endpoint.
    pub kv_state_endpoint: Option<EndpointId>,
    /// HF repo name or local model path. Empty means name-only registration
    /// (no tokenizer / chat-template on the card). An HF repo is fetched
    /// without weight files; the engine loads weights itself.
    pub model_name: String,
    /// Public-facing model name (operator CLI override). When unset, the
    /// served name falls back to `Description.served_model_name`, then to
    /// `Description.model`.
    pub served_model_name: Option<String>,
    /// Whether the engine consumes tokens (`Tokens`) or raw text (`Text`).
    pub model_input: ModelInput,
    /// Comma-separated list, e.g. `"chat,completions"`.
    /// Accepted values: `chat`, `completions`, `embedding`/`embeddings`,
    /// `classify`, `tensor`, `prefill` (see `parse_endpoint_types`).
    pub endpoint_types: String,
    /// Optional path to a custom Jinja chat template. When `None`, the
    /// template shipped with `model_name` is used.
    pub custom_jinja_template: Option<PathBuf>,
    /// Optional tool-call parser name written to model runtime metadata.
    pub tool_call_parser: Option<String>,
    /// Optional reasoning parser name written to model runtime metadata.
    pub reasoning_parser: Option<String>,
    /// Whether templates should omit tools when `tool_choice` is `none`.
    pub exclude_tools_when_tool_choice_none: bool,
    /// Whether this worker should keep an in-process KV indexer.
    pub enable_local_indexer: bool,
    /// Kill switch for KV-aware-routing publishers. When `false`, the KV
    /// event sources of the entry get no publisher.
    pub enable_kv_routing: bool,
    /// Per-endpoint Prometheus metric labels appended to every metric.
    /// Common labels: `("model", "<served-name>")`.
    pub metrics_labels: Vec<(String, String)>,
    /// Disaggregation role for this worker.
    ///
    /// `Aggregated` (default) registers the model with the parsed
    /// `endpoint_types`. `Prefill` registers with the legacy `ModelType::Prefill`
    /// marker bit (no OpenAI surface — dual-emitted for cross-version compat)
    /// and `WorkerType::Prefill`, so the frontend's prefill router targets it
    /// via `worker_type`. `Decode` keeps `endpoint_types` and honors
    /// `enable_local_indexer` for its KV event sources. `Encode` registers as
    /// `WorkerType::Encode` with topology needs
    /// `[[Prefill, Decode], [Aggregated]]`; it force-disables the local KV
    /// indexer.
    pub disaggregation_mode: DisaggregationMode,
    /// Operator override of the canary. `Worker` resolves precedence: this
    /// field > `DYN_HEALTH_CHECK_PAYLOAD` env. Python sets this via
    /// `--health-check-payload` / env; Rust-only launchers leave it `None`
    /// and let `Worker` read the env directly. With neither, the endpoint
    /// has no canary.
    pub health_check_payload: Option<serde_json::Value>,
    /// Structural-tag guided-decoding policy. Presence enables structural tags.
    pub structural_tag: Option<StructuralTagConfig>,
    /// Runtime / transport overrides used when constructing the
    /// `DistributedRuntime`.
    pub runtime: RuntimeConfig,
    /// When `true`, this worker declares an upstream `Encode` dependency in
    /// its topology `needs`. Meaningful only for `Prefill` and `Aggregated`
    /// roles -- setting it on `Decode` or `Encode` is rejected when the
    /// `Worker` starts, with `BackendError::InvalidArgument`.
    pub route_to_encoder: bool,
    /// Publish the worker's engine routes through an auxiliary RL discovery endpoint.
    pub enable_rl: bool,
    /// Optional RL topology and weight-transfer metadata published by the worker.
    pub rl_metadata: Option<crate::RlWorkerMetadata>,
    /// Optional frontend media decoding and fetch policy advertised on the
    /// model deployment card.
    pub media_decoder: Option<MediaDecoder>,
    pub media_fetcher: Option<MediaFetcher>,
    /// Deployment-level default thinking mode written to runtime metadata.
    pub default_thinking_mode: Option<String>,
}

impl WorkerConfig {
    /// Effective `enable_local_indexer`, accounting for disaggregation
    /// mode. Encode workers force this off because they don't
    /// host the in-process KV indexer endpoint and must not advertise it.
    pub(crate) fn effective_enable_local_indexer(&self) -> bool {
        self.enable_local_indexer && !self.disaggregation_mode.is_encode()
    }
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            namespace: "dynamo".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            kv_state_endpoint: None,
            model_name: String::new(),
            served_model_name: None,
            model_input: ModelInput::Tokens,
            endpoint_types: "chat,completions".to_string(),
            custom_jinja_template: None,
            tool_call_parser: None,
            reasoning_parser: None,
            exclude_tools_when_tool_choice_none: true,
            enable_local_indexer: true,
            enable_kv_routing: true,
            metrics_labels: Vec::new(),
            disaggregation_mode: DisaggregationMode::Aggregated,
            health_check_payload: None,
            structural_tag: None,
            runtime: RuntimeConfig::default(),
            route_to_encoder: false,
            enable_rl: false,
            rl_metadata: None,
            media_decoder: None,
            media_fetcher: None,
            default_thinking_mode: None,
        }
    }
}

/// Whether the `close` of the connection is still owed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LifecycleState {
    /// The worker holds a live connection: `close` is owed one time.
    Connected,
    /// `close` ran. It does not run again.
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineRouteLifecycle {
    Starting,
    Running,
    ShuttingDown,
}

/// The serving endpoint's discovery state while the worker runs: what
/// discovery holds, and the live readiness of the entry. Guarded by the lock
/// that serializes discovery changes while engine routes run; each register
/// or unregister call then goes through [`reconcile_discovery`] under that
/// lock.
#[derive(Debug)]
struct Withdrawal {
    /// Whether the endpoint is in discovery after the last successful
    /// change. `None` while unknown: a change that failed or was cancelled
    /// may still have taken effect, so the next reconcile makes its call
    /// again. Some discovery stores refuse to remove an absent instance.
    is_registered: Option<bool>,
    /// The readiness of the entry, if it reports one. Every decision reads
    /// its live value; nothing caches it.
    readiness: Option<tokio::sync::watch::Receiver<bool>>,
    /// Test seam: decides how each discovery call goes.
    #[cfg(test)]
    discovery_gate: Option<Arc<DiscoveryGate>>,
}

impl Withdrawal {
    fn new(readiness: Option<tokio::sync::watch::Receiver<bool>>) -> Self {
        Self {
            // Serving starts by registering the endpoint.
            is_registered: Some(true),
            readiness,
            #[cfg(test)]
            discovery_gate: None,
        }
    }

    /// The latest readiness of the entry, read now: `true` while the engine
    /// takes new requests, and for an entry that reports no readiness. It is
    /// whether the serving endpoint belongs in discovery.
    fn is_engine_ready(&self) -> bool {
        self.readiness
            .as_ref()
            .is_none_or(|readiness| *readiness.borrow())
    }
}

/// Test seam for discovery calls. [`reconcile_discovery`] runs it inside its
/// shutdown-cancellable select, around the real register or unregister call,
/// so a test can make that call fail, fail after it took effect, or wait,
/// exactly where a slow or broken discovery store would.
#[cfg(test)]
#[derive(Debug)]
struct DiscoveryGate {
    /// What the next calls do, in order; once it is empty, calls go through.
    script: std::sync::Mutex<std::collections::VecDeque<GateStep>>,
    /// The direction of every call that reached the gate (`true` = register).
    attempts: std::sync::Mutex<Vec<bool>>,
}

#[cfg(test)]
#[derive(Debug)]
enum GateStep {
    /// The call fails without reaching discovery.
    Fail,
    /// The call reaches discovery and takes effect, then reports a failure.
    FailAfterCall,
    /// The call notifies `entered`, then waits for `release` before it
    /// reaches discovery.
    Hold {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    },
    /// The call takes effect, then notifies `entered` and waits for
    /// `release` before it returns.
    HoldAfterCall {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    },
}

#[cfg(test)]
impl DiscoveryGate {
    fn new(steps: impl IntoIterator<Item = GateStep>) -> Arc<Self> {
        Arc::new(Self {
            script: std::sync::Mutex::new(steps.into_iter().collect()),
            attempts: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Runs right before the real call: records it, then runs the next step
    /// if it acts before the call. Returns the step to run after the call.
    async fn before_call(&self, register: bool) -> anyhow::Result<Option<GateStep>> {
        self.attempts.lock().unwrap().push(register);
        // The guard is dropped at the end of this statement, before any await.
        let step = self.script.lock().unwrap().pop_front();
        match step {
            Some(GateStep::Fail) => anyhow::bail!("scripted discovery failure"),
            Some(GateStep::Hold { entered, release }) => {
                entered.notify_one();
                release.notified().await;
                Ok(None)
            }
            after_call => Ok(after_call),
        }
    }

    /// Runs right after the real call succeeded.
    async fn after_call(step: Option<GateStep>) -> anyhow::Result<()> {
        match step {
            Some(GateStep::FailAfterCall) => {
                anyhow::bail!("scripted discovery failure after the call took effect")
            }
            Some(GateStep::HoldAfterCall { entered, release }) => {
                entered.notify_one();
                release.notified().await;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn attempts(&self) -> Vec<bool> {
        self.attempts.lock().unwrap().clone()
    }
}

/// Delay before retrying a discovery change that following the readiness of
/// the entry could not make.
const READINESS_RETRY_INTERVAL: Duration = Duration::from_secs(1);

/// The sidecar host for one entry of an engine connection.
///
/// The runner made the connection and accepted the entry.
/// [`run_with_drt`](Self::run_with_drt) registers the model, serves the
/// endpoint and, at the end, closes the connection one time.
pub struct Worker {
    /// What the entry serves. `description.worker` has the worker settings.
    description: Description,
    /// The serving object of the entry: each request is one call.
    serving: Arc<dyn Serving<Tokens>>,
    /// The KV event sources of the entry, until the publishers take them. A
    /// source that the plugin pushes is `Send` and not `Sync`; the mutex
    /// keeps the worker `Sync`, so that a host can spawn its future.
    kv_events: parking_lot::Mutex<Vec<KvEventSource>>,
    /// The connection that the entry came from. The worker ends it with
    /// `close`, which fires the calls token first.
    connection: HostedConnection,
    /// Fired when the connection reports its loss, before the shutdown
    /// token. The shutdown then runs the loss sequence.
    engine_lost: CancellationToken,
    /// How long `connect` took: the value of the model load time gauge.
    connect_time: Duration,
    state: LifecycleState,
    /// Gates the administrative routes so they cannot run before the serving
    /// endpoint is registered or after shutdown begins. Concurrent read guards
    /// let independent routes run in parallel while shutdown waits for accepted
    /// route futures to exit.
    engine_route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    /// Serializes discovery changes while engine routes run (following the
    /// readiness of the entry) and shutdown's final lifecycle transition, and
    /// holds what each decision reads, so a readiness pass cannot re-register
    /// a worker that shuts down.
    engine_route_mutation: Arc<tokio::sync::Mutex<Withdrawal>>,
    /// Signals in-flight administrative route futures and discovery changes
    /// to stop.
    engine_route_shutdown: CancellationToken,
    /// KV-aware-routing publisher handles. Dropped in `cleanup_once` while NATS is alive.
    publishers: Option<PublisherHandles>,
    /// Framework-owned lifecycle gauges. Set in `setup_publishing`; observed
    /// in `cleanup_once` and the drain step.
    lifecycle: Option<crate::metrics::LifecycleGauges>,
    /// This worker's backend admission gate, which its token pipeline admits
    /// network requests through. Created as the worker serves, for its
    /// component.
    admission_gate: WorkerAdmissionGate,
}

impl Worker {
    /// A `Worker` for an entry that the host accepted, and the connection that
    /// gave it. The worker serves the tokens payload: an entry with another
    /// payload is an invalid argument.
    pub fn new(entry: Entry, connection: HostedConnection) -> Result<Self, DynamoError> {
        let Entry {
            description,
            serving,
            readiness,
            kv_events,
            ..
        } = entry;
        let EntryServing::Tokens(serving) = serving else {
            return Err(err(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!(
                    "the worker serves the tokens payload; the payload of entry '{}' is {NOT_BUILT}",
                    description.endpoint_name()
                ),
            ));
        };
        Ok(Self {
            description,
            serving,
            kv_events: parking_lot::Mutex::new(kv_events),
            connection,
            engine_lost: CancellationToken::new(),
            connect_time: Duration::ZERO,
            state: LifecycleState::Connected,
            engine_route_lifecycle: Arc::new(tokio::sync::RwLock::new(
                EngineRouteLifecycle::Starting,
            )),
            engine_route_mutation: Arc::new(tokio::sync::Mutex::new(Withdrawal::new(readiness))),
            engine_route_shutdown: CancellationToken::new(),
            publishers: None,
            lifecycle: None,
            admission_gate: WorkerAdmissionGate::default(),
        })
    }

    /// How long the `connect` that gave the connection took. The worker
    /// reports it as the model load time.
    pub fn with_connect_time(mut self, connect_time: Duration) -> Self {
        self.connect_time = connect_time;
        self
    }

    /// Serve the entry on the runtime of the sidecar until `shutdown` fires or
    /// the connection reports its loss. Takes owned `self`: a `Worker` is
    /// single-shot.
    ///
    /// The stop sequence, after `shutdown` (mirrors
    /// `graceful_shutdown_with_discovery` in
    /// `components/src/dynamo/common/utils/graceful_shutdown.py`):
    ///   1. Withdraw: `endpoint.unregister_endpoint_instance()`, so the router
    ///      places no new call.
    ///   2. Sleep `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` (default 5s) to
    ///      let in-flight router decisions complete.
    ///   3. A prefill worker waits its drain budget
    ///      (`DYN_PREFILL_DRAIN_TIMEOUT_S`, default 30s), so that a decode
    ///      peer can pull the KV data.
    ///   4. `close` of the connection, while NATS / etcd are still reachable.
    ///      The calls token fires first: a call that is still open ends with
    ///      an engine-shutdown error.
    ///   5. Return. The caller drives `runtime.shutdown()` for request-plane
    ///      drain and transport teardown.
    ///
    /// The loss sequence, after the connection reports its loss:
    ///   1. Withdraw.
    ///   2. Fire the calls token: the open calls end at once.
    ///   3. The grace period.
    ///   4. `close` of the connection.
    ///   5. Return the error of the loss, so the process exits with a failure
    ///      and its supervisor restarts it.
    ///
    /// A loss that arrives after `shutdown` fired does not change the stop
    /// sequence. `close` runs one time on each path, also when serving fails
    /// before the endpoint is up.
    pub async fn run_with_drt(
        mut self,
        drt: DistributedRuntime,
        shutdown: CancellationToken,
    ) -> Result<(), DynamoError> {
        // Mirror `dynamo_runtime::Worker::execute`'s shutdown deadline:
        // once a signal arrives, the orchestrator + close must finish
        // within `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` seconds (plus the
        // grace-period sleep, which is a fixed wait rather than a hang
        // risk), otherwise we exit(911). Healthy long-running workers
        // never hit this — the timer only starts after `shutdown` is
        // cancelled. A lost connection starts the same timer.
        let runtime = drt.runtime().clone();
        let connection = self.connection.clone();
        let engine_lost = self.engine_lost.clone();
        let outcome = {
            let inner_fut = self.run_inner(drt, &shutdown);
            tokio::pin!(inner_fut);

            let (finished, lost) = tokio::select! {
                biased;
                result = &mut inner_fut => (Some(result), None),
                _ = shutdown.cancelled() => (None, None),
                error = connection.lost() => (None, Some(error)),
            };
            match finished {
                Some(result) => result,
                None => {
                    if let Some(error) = &lost {
                        tracing::error!(%error, "Engine lost; shutting down the worker");
                        // Before the shutdown token, so that the shutdown
                        // reads the loss.
                        engine_lost.cancel();
                        shutdown.cancel();
                    }
                    runtime.mark_shutting_down();
                    let timeout = graceful_shutdown_timeout();
                    let grace = grace_period_secs();
                    let deadline = shutdown_deadline(timeout, grace);
                    tracing::debug!(
                        "graceful shutdown started; deadline {}s ({}s timeout + {:.2}s grace)",
                        deadline.as_secs(),
                        timeout.as_secs(),
                        grace,
                    );
                    let result = match tokio::time::timeout(deadline, &mut inner_fut).await {
                        Ok(result) => result,
                        Err(_) => {
                            tracing::error!(
                                "Graceful shutdown exceeded {}s; force-exiting with code 911. \
                                 Set DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT to override.",
                                deadline.as_secs()
                            );
                            std::process::exit(911);
                        }
                    };
                    match lost {
                        Some(error) => {
                            if let Err(stopped) = result {
                                tracing::warn!(error = %stopped, "Worker shutdown failed");
                            }
                            Err(error)
                        }
                        None => result,
                    }
                }
            }
        };

        // Final safety net: the connection is closed on every path. No-op if
        // the orchestrator already closed it.
        runtime.mark_shutting_down();
        self.cleanup_once().await;

        outcome
    }

    /// Resolve the endpoint of the entry, set up its publishers, and serve
    /// requests until shutdown. The caller owns the close of the connection.
    async fn run_inner(
        &mut self,
        drt: DistributedRuntime,
        shutdown: &CancellationToken,
    ) -> Result<(), DynamoError> {
        // Before anything is published: a setting that the worker cannot
        // serve fails with nothing in discovery.
        validate_llm_model_input(self.description.worker.model_input)?;
        validate_route_to_encoder(&self.description.worker)?;

        let (namespace, component_name, endpoint_name) = {
            let config = &self.description.worker;
            (
                config.namespace.clone(),
                config.component.clone(),
                config.endpoint.clone(),
            )
        };
        let component = drt
            .namespace(&namespace)
            .and_then(|ns| ns.component(&component_name))
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::CannotConnect),
                    format!("component: {e}"),
                )
            })?;
        let endpoint = component.endpoint(&endpoint_name);
        tracing::debug!(
            namespace = %namespace,
            component = %component_name,
            endpoint = %endpoint_name,
            "component and endpoint resolved"
        );

        // Shutdown arrived before the worker published anything. The caller
        // closes the connection.
        if shutdown.is_cancelled() {
            tracing::info!("Shutdown signal observed before the worker served; exiting cleanly");
            return Ok(());
        }

        let engine_metrics = crate::metrics::EngineMetrics::with_model(
            endpoint.clone(),
            &self.description.model,
            self.description.served_model_name.as_deref(),
        );

        // Framework-owned lifecycle gauges (cleanup_time, drain_time,
        // model_load_time) — always emitted.
        let lifecycle =
            crate::metrics::LifecycleGauges::new(&engine_metrics, self.connect_time.as_secs_f64())?;

        self.setup_publishing(&endpoint, lifecycle).await?;

        // A signal arrived while the publishers were set up. Skip the serve
        // loop and run the orchestrator directly, so that `close` still runs
        // while the runtime is alive.
        if shutdown.is_cancelled() {
            tracing::info!(
                "Shutdown signal observed before the endpoint started; running orchestrator"
            );
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        }

        self.serve_with_orchestrator(endpoint, shutdown.clone())
            .await
    }

    /// Build the KV-event publishers from the KV event sources of the entry.
    /// KV events flow on the engine's own threads (pushed, or over ZMQ). The
    /// setup is skipped when KV routing is off or the entry has no source, and
    /// KV events additionally require a block size. The lifecycle gauges are
    /// independent of the sources.
    async fn setup_publishing(
        &mut self,
        endpoint: &dynamo_runtime::component::Endpoint,
        lifecycle: crate::metrics::LifecycleGauges,
    ) -> Result<(), DynamoError> {
        self.lifecycle = Some(lifecycle);
        let config = &self.description.worker;
        if !config.enable_kv_routing {
            tracing::debug!("enable_kv_routing=false; skipping kv publishers");
            return Ok(());
        }
        let (worker_type, _) = resolve_worker_type_and_needs(config);
        let first_token_source = FirstTokenSource::for_endpoint(endpoint, worker_type).await;
        let kv_sources = std::mem::take(self.kv_events.get_mut());
        if kv_sources.is_empty() {
            tracing::debug!("the entry has no KV event sources; skipping KV publishers");
            self.publishers = Some(PublisherHandles::lifecycle_only(first_token_source));
            return Ok(());
        }
        let enable_local_indexer = config.effective_enable_local_indexer();
        let kv_cache_block_size = self
            .description
            .tokens
            .as_ref()
            .and_then(|tokens| tokens.kv_cache_block_size);
        tracing::debug!(
            kv_sources = kv_sources.len(),
            enable_local_indexer,
            kv_cache_block_size = ?kv_cache_block_size,
            "Starting KV-aware-routing publishers"
        );
        let kv_state_endpoint = match &config.kv_state_endpoint {
            Some(endpoint) => endpoint.clone(),
            None => {
                let endpoint = endpoint.id();
                tracing::debug!(
                    %endpoint,
                    "No KV-state endpoint configured; using the serving endpoint"
                );
                endpoint
            }
        };
        let handles = setup_publishers(
            endpoint,
            &kv_state_endpoint,
            kv_sources,
            kv_cache_block_size,
            enable_local_indexer,
            first_token_source,
        )?;
        self.publishers = Some(handles);
        Ok(())
    }

    async fn activate_engine_routes(&self) {
        let mut lifecycle = self.engine_route_lifecycle.write().await;
        debug_assert_eq!(*lifecycle, EngineRouteLifecycle::Starting);
        *lifecycle = EngineRouteLifecycle::Running;
    }

    async fn begin_engine_route_shutdown(&self) {
        self.engine_route_shutdown.cancel();
        let _mutation = self.engine_route_mutation.lock().await;
        let mut lifecycle = self.engine_route_lifecycle.write().await;
        *lifecycle = EngineRouteLifecycle::ShuttingDown;
    }

    /// Register the Dynamo-owned model taint update on the runtime system server.
    ///
    /// It mutates the worker's discovery metadata and therefore applies
    /// uniformly to every engine.
    fn register_model_taint_update_route(&self, endpoint: &dynamo_runtime::component::Endpoint) {
        endpoint.drt().engine_routes().register(
            MODEL_TAINT_UPDATE_ROUTE,
            model_taint_update_callback(
                endpoint.clone(),
                self.engine_route_lifecycle.clone(),
                self.engine_route_shutdown.clone(),
            ),
        );
    }

    /// The end of serving, shared by every shutdown path: withdraw the
    /// endpoint from discovery, then run the stop sequence, or the loss
    /// sequence if the connection reported its loss.
    async fn orchestrator_steps(&mut self, endpoint: &dynamo_runtime::component::Endpoint) {
        endpoint.drt().runtime().mark_shutting_down();
        if let Err(e) = endpoint.unregister_endpoint_instance().await {
            tracing::warn!(error = %e, "discovery unregister failed");
        } else {
            tracing::info!("Endpoint unregistered from discovery");
        }
        self.run_engine_shutdown_steps().await;
    }

    /// Close the connection one time. `close` of the hosted connection fires
    /// the calls token, then runs `close` of the plugin under its time limit.
    async fn cleanup_once(&mut self) {
        if self.state == LifecycleState::Closed {
            return;
        }
        let cleanup_start = std::time::Instant::now();
        match self.connection.close().await {
            CloseOutcome::Closed => tracing::info!("Engine connection closed"),
            CloseOutcome::NotEnded => {
                tracing::error!("close of the engine connection did not end")
            }
        }
        let cleanup_elapsed = cleanup_start.elapsed().as_secs_f64();
        // Record the close latency on dynamo_component_cleanup_time_seconds.
        // The gauge is operator-useful when scraped in the brief window
        // between close-complete and pod-terminate.
        if let Some(lifecycle) = self.lifecycle.as_ref() {
            lifecycle.observe_cleanup_time(cleanup_elapsed);
        }
        // Drop publisher handles AFTER the close so the engine's last KV events
        // complete. The worker completion publisher follows the serving endpoint's process-local
        // lifetime; its channel closes naturally when the adapter and any request clones drop.
        self.publishers = None;
        // Mark closed even when `close` did not end, so a follow-up call no-ops.
        self.state = LifecycleState::Closed;
    }

    /// Register the model, serve the endpoint, and run the shutdown
    /// orchestrator. Returns when either the serve loop exits or `shutdown`
    /// is cancelled.
    async fn serve_with_orchestrator(
        &mut self,
        endpoint: dynamo_runtime::component::Endpoint,
        shutdown: CancellationToken,
    ) -> Result<(), DynamoError> {
        let config = self.description.worker.clone();
        let model_type = resolve_model_type(&config)?;
        let (worker_type, needs) = resolve_worker_type_and_needs(&config);
        let rl_config = if config.enable_rl {
            Some(
                crate::rl::prepare_endpoint(&endpoint, config.rl_metadata.clone()).map_err(
                    |error| {
                        err(
                            ErrorType::Backend(BackendError::InvalidArgument),
                            format!("RL endpoint configuration: {error}"),
                        )
                    },
                )?,
            )
        } else {
            None
        };
        let mut local_model = build_local_model(&self.description).await?;
        tracing::debug!("local model built");

        // The worker admits its network requests through this gate. Create it
        // before the model is published, so an invalid admission configuration
        // fails startup with nothing published; the ingress below gets the
        // same gate.
        self.admission_gate.get_or_create(endpoint.component())?;

        local_model
            .attach(
                &endpoint,
                model_type,
                config.model_input,
                None,
                Some(worker_type),
                needs,
            )
            .await
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("model attach: {e}"),
                )
            })?;
        tracing::debug!("model registered with discovery");

        self.register_model_taint_update_route(&endpoint);

        tracing::info!(
            "Serving {} on {}.{}.{}",
            self.description
                .served_name()
                .unwrap_or(&self.description.model),
            config.namespace,
            config.component,
            config.endpoint
        );

        // The call wrapper of the entry. It ends each open call when the calls
        // token of the connection fires.
        let role = self.description.role();
        let takes_release = self.description.release == ReleaseRule::EncoderResult;
        let mut engine_adapter = EngineAdapter::new(self.serving.clone(), role)
            .with_release_requests(takes_release)
            .with_calls_token(self.connection.calls_token());
        if let Some(source) = self
            .publishers
            .as_ref()
            .and_then(PublisherHandles::first_token_source)
        {
            engine_adapter = engine_adapter.with_first_token_source(source);
        }
        let engine_adapter = Arc::new(engine_adapter);
        let lifecycle_role = match role {
            DisaggregationMode::Prefill => LifecycleOperationRole::Prefill,
            DisaggregationMode::Decode => LifecycleOperationRole::Decode,
            DisaggregationMode::Encode => LifecycleOperationRole::Encode,
            DisaggregationMode::Aggregated => LifecycleOperationRole::Worker,
        };
        // Network requests are admitted through this worker's gate
        // before they reach the engine, sized by the model card it
        // registered above; the local health-check probe below calls
        // the adapter directly, outside admission.
        let admission_gate = self.admission_gate.get()?;
        admission_gate.record_model_card(local_model.card());
        let admitted_engine = if takes_release {
            // A release request of the entry passes a full gate: it frees what
            // an earlier call holds.
            AdmissionEngine::new_with_cleanup(
                admission_gate,
                engine_adapter.clone(),
                PreprocessedRequest::is_encoder_result_release,
            )
        } else {
            AdmissionEngine::new(admission_gate, engine_adapter.clone())
        };
        let ingress = Ingress::for_engine_with_lifecycle_role(admitted_engine, lifecycle_role)
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("ingress: {e}"),
                )
            })?;
        // The canary sends JSON; this wrapper gives the token pipeline a JSON
        // surface for it.
        let probe_engine: dynamo_runtime::local_endpoint_registry::LocalAsyncEngine =
            Arc::new(JsonProbeAdapter::new(engine_adapter));

        let metrics_labels = if config.metrics_labels.is_empty() {
            None
        } else {
            Some(config.metrics_labels.clone())
        };

        // Hold a registration with the DRT's graceful-shutdown tracker for
        // the entire serve + orchestrate window. If `Runtime::shutdown` is
        // initiated externally, its Phase 2 wait will block on this guard
        // (in addition to the endpoint's own registration), so Phase 3
        // (NATS/etcd teardown) doesn't fire until our `orchestrator_steps`
        // — discovery unregister, grace period, drain, close — finishes.
        let _orchestrator_registration = endpoint.drt().register_graceful_task();

        // The operator sets the canary. Precedence: WorkerConfig (Python
        // argparse plumbs CLI/env here) > DYN_HEALTH_CHECK_PAYLOAD env. Each
        // one gets the `_HEALTH_CHECK` marker so an engine can branch on a
        // probe. With neither, the endpoint has no canary.
        let probe = operator_canary_payload(&config);

        let mut builder = endpoint
            .endpoint_builder()
            .handler(ingress)
            .metrics_labels(metrics_labels)
            .graceful_shutdown(true);
        if let Some(payload) = probe {
            builder = builder.health_check_payload(payload);
            // The runtime's `HealthCheckManager` fires the canary by looking
            // up a `LocalAsyncEngine` for this endpoint name. Register the
            // JSON-shaped probe engine so the probe exercises the same call
            // path as real traffic.
            builder = builder.register_local_engine(probe_engine).map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("register_local_engine: {e}"),
                )
            })?;
        }
        // Readiness is this worker's to publish: it is not serviceable until every
        // mandatory endpoint is registered and the engine routes are open. The
        // hold suppresses the whole process's readiness, so covering the primary
        // endpoint also covers the RL endpoint registered further down.
        let readiness_hold = ReadinessHold::take(endpoint.drt().system_health(), endpoint.name());

        let start_fut = builder.start_with_registration();
        tokio::pin!(start_fut);
        let primary_endpoint = tokio::select! {
            biased;
            result = &mut start_fut => match result {
                Ok(endpoint) => endpoint,
                Err(error) => {
                    self.begin_engine_route_shutdown().await;
                    self.orchestrator_steps(&endpoint).await;
                    return Err(err(
                        ErrorType::Backend(BackendError::Unknown),
                        format!("serve: {error}"),
                    ));
                }
            },
            _ = shutdown.cancelled() => {
                self.begin_engine_route_shutdown().await;
                self.orchestrator_steps(&endpoint).await;
                return Ok(());
            }
        };

        // A signal can arrive while primary registration is in flight. Keep
        // routes closed and tear the endpoint back down rather than briefly
        // accepting administrative calls during shutdown.
        if shutdown.is_cancelled() {
            self.begin_engine_route_shutdown().await;
            set_worker_health(&endpoint, HealthStatus::NotReady);
            if let Err(error) = primary_endpoint.shutdown().await {
                tracing::warn!(%error, "primary endpoint shutdown failed");
            }
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        }

        // Administrative routes are registered above, but remain gated until
        // the exact primary discovery instance is callable.
        self.activate_engine_routes().await;

        let rl_endpoint = if let Some(rl_config) = rl_config {
            match crate::rl::serve_endpoint(&endpoint, rl_config).await {
                Ok(endpoint) => Some(endpoint),
                Err(error) => {
                    self.begin_engine_route_shutdown().await;
                    set_worker_health(&endpoint, HealthStatus::NotReady);
                    if let Err(shutdown_error) = primary_endpoint.shutdown().await {
                        tracing::warn!(%shutdown_error, "primary endpoint shutdown failed");
                    }
                    self.orchestrator_steps(&endpoint).await;
                    return Err(err(
                        ErrorType::Backend(BackendError::Unknown),
                        format!("RL endpoint setup: {error}"),
                    ));
                }
            }
        } else {
            None
        };

        // The endpoint registered itself in discovery when it started: the
        // runtime has no start without that. An entry that is not ready at
        // the start gets no placement before its first true, so withdraw it
        // here, before the worker says that it is ready. Its model card stays.
        //
        // Opening the routes and registering the RL endpoint are both awaits, so
        // a signal can land after the check above, and the pass waits for
        // discovery. A signal that is there, or that comes during the pass, ends
        // the pass: the worker does not publish a readiness that shutdown has
        // already invalidated, and it does not wait for discovery to answer.
        let first_pass = tokio::select! {
            biased;
            _ = shutdown.cancelled() => None,
            pass = reconcile_engine_readiness(
                &endpoint,
                &self.engine_route_lifecycle,
                &self.engine_route_mutation,
                &self.engine_route_shutdown,
            ) => Some(pass),
        };
        let Some(first_pass) = first_pass else {
            self.begin_engine_route_shutdown().await;
            set_worker_health(&endpoint, HealthStatus::NotReady);
            if let Some(rl_endpoint) = rl_endpoint
                && let Err(error) = rl_endpoint.shutdown().await
            {
                tracing::warn!(%error, "RL discovery endpoint shutdown failed");
            }
            if let Err(error) = primary_endpoint.shutdown().await {
                tracing::warn!(%error, "primary endpoint shutdown failed");
            }
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        };
        let is_placed = matches!(
            first_pass,
            Reconciled::Unchanged | Reconciled::Changed { registered: true }
        );

        // First instant the worker is serviceable: every mandatory endpoint is
        // registered, the token is uncancelled, and engine routes are open. The
        // hold taken before registration is what kept the runtime from reporting
        // ready before this point; drop it here, because the write below
        // publishes readiness through the very signal it suppresses. An entry
        // on hold is not ready: following its readiness writes `Ready` when it
        // registers the endpoint.
        drop(readiness_hold);
        let health = if is_placed {
            HealthStatus::Ready
        } else {
            HealthStatus::NotReady
        };
        set_worker_health(&endpoint, health);

        // An entry that reports readiness leaves discovery while its engine
        // takes no new requests and returns when it does; for an entry that
        // reports none, following returns at once. The future is dropped when
        // the select below ends, before shutdown takes the mutation lock.
        let following = {
            let endpoint = endpoint.clone();
            let lifecycle = self.engine_route_lifecycle.clone();
            let mutation = self.engine_route_mutation.clone();
            let route_shutdown = self.engine_route_shutdown.clone();
            async move {
                follow_engine_readiness(&endpoint, &lifecycle, &mutation, &route_shutdown).await;
                std::future::pending::<()>().await
            }
        };

        let serve_fut = primary_endpoint.wait();
        tokio::pin!(serve_fut);

        let serve_result = tokio::select! {
            biased;
            result = &mut serve_fut => {
                match result {
                    // Endpoint exited cleanly (e.g. DRT primary token
                    // cancelled it) — run the orchestrator so drain/close
                    // don't race transport teardown.
                    Ok(()) => {
                        tracing::info!(
                            "Endpoint completed gracefully; running shutdown orchestration"
                        );
                        Ok(())
                    }
                    // Serve errored; cleanup_once in run_with_drt is the safety net.
                    Err(e) => {
                        Err(err(
                            ErrorType::Backend(BackendError::Unknown),
                            format!("serve: {e}"),
                        ))
                    }
                }
            }
            _ = shutdown.cancelled() => {
                tracing::info!("Received shutdown signal; running graceful orchestration");
                Ok(())
            }
            () = following => unreachable!("following engine readiness never completes"),
        };

        // Cancel accepted route futures and discovery changes, wait for their
        // shared lifecycle guards and any discovery-mutation critical section,
        // then close the routes. No readiness pass can re-register after the
        // final unregister.
        self.begin_engine_route_shutdown().await;

        // Symmetric with the ready write: stop advertising ready before the
        // orchestrator drains and unregisters.
        set_worker_health(&endpoint, HealthStatus::NotReady);

        if let Some(rl_endpoint) = rl_endpoint
            && let Err(error) = rl_endpoint.shutdown().await
        {
            tracing::warn!(%error, "RL discovery endpoint shutdown failed");
        }

        self.orchestrator_steps(&endpoint).await;
        serve_result
    }

    /// What follows the withdraw, with the configured grace period: the loss
    /// sequence if the connection reported its loss, the stop sequence
    /// otherwise.
    async fn run_engine_shutdown_steps(&mut self) {
        let grace = grace_period_secs();
        if self.engine_lost.is_cancelled() {
            self.run_engine_loss_steps_with_grace(grace).await
        } else {
            self.run_engine_shutdown_steps_with_grace(grace).await
        }
    }

    /// The stop sequence after the withdraw: grace period sleep → prefill
    /// drain wait → `cleanup_once()`. The grace period is explicit so that
    /// unit tests can assert on the order without setting
    /// `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` (which is process-global
    /// and would race other parallel tests).
    async fn run_engine_shutdown_steps_with_grace(&mut self, grace: f64) {
        if grace > 0.0 {
            tracing::info!("Grace period {:.2}s before drain", grace);
            tokio::time::sleep(Duration::from_secs_f64(grace)).await;
        }

        let drain_start = std::time::Instant::now();
        self.wait_for_prefill_drain().await;
        let drain_elapsed = drain_start.elapsed().as_secs_f64();
        if let Some(lifecycle) = self.lifecycle.as_ref() {
            lifecycle.observe_drain_time(drain_elapsed);
        }

        self.cleanup_once().await;
    }

    /// The loss sequence after the withdraw: fire the calls token → grace
    /// period sleep → `cleanup_once()`. The engine is gone, so its open calls
    /// end at once and no drain is waited for. The grace period still lets
    /// in-flight router decisions complete before the process exits.
    async fn run_engine_loss_steps_with_grace(&mut self, grace: f64) {
        self.connection.calls_token().cancel();
        if grace > 0.0 {
            tracing::info!("Grace period {:.2}s before close", grace);
            tokio::time::sleep(Duration::from_secs_f64(grace)).await;
        }
        self.cleanup_once().await;
    }

    /// Hold a prefill worker open for its drain budget, so the close doesn't
    /// free GPU memory a decode peer is still pulling.
    ///
    /// Prefill-only: aggregated/decode workers return immediately. An entry
    /// does not report when its KV transfers are done, so the wait is the
    /// whole budget: `DYN_PREFILL_DRAIN_TIMEOUT_S` capped at
    /// `graceful_shutdown_timeout - CLEANUP_RESERVE_S`.
    async fn wait_for_prefill_drain(&self) {
        if !self.description.role().is_prefill() {
            return;
        }
        let configured = drain_timeout_secs();
        let cap = (graceful_shutdown_timeout().as_secs_f64() - CLEANUP_RESERVE_S).max(0.0);
        let budget = configured.min(cap);
        tracing::info!(
            "drain: waiting {:.1}s for the KV transfers of prefill",
            budget
        );
        tokio::time::sleep(Duration::from_secs_f64(budget)).await;
        tracing::info!("drain: done; closing the connection");
    }
}

/// Publish worker readiness on both layers the runtime's health route reads.
///
/// `SystemHealth::get_health_status` consults `use_endpoint_health_status`, then
/// the canary targets, and only falls back to the process-wide status last. The
/// operator renders those two shapes on different containers — worker base
/// containers get `DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS`, failover engine
/// containers have it stripped — so a write to either layer alone is invisible
/// to half the fleet.
///
/// `Ready` goes through `set_endpoint_registered`, which skips the endpoint
/// layer whenever that endpoint owns a canary target. Writing the target
/// `Ready` here instead would report readiness the canary has not yet verified.
fn set_worker_health(endpoint: &dynamo_runtime::component::Endpoint, status: HealthStatus) {
    let system_health = endpoint.drt().system_health();
    let mut system_health = system_health.lock();
    match status {
        HealthStatus::Ready => system_health.set_endpoint_registered(endpoint.name()),
        HealthStatus::NotReady => {
            system_health.set_endpoint_health_status(endpoint.name(), HealthStatus::NotReady)
        }
    }
    system_health.set_health_status(status);
}

/// Drain-budget resolver: `DYN_PREFILL_DRAIN_TIMEOUT_S` with the same
/// validation policy as `grace_period_secs` (invalid → default, negative
/// → 0).
fn drain_timeout_secs() -> f64 {
    match std::env::var(DRAIN_TIMEOUT_ENV) {
        Err(_) => DEFAULT_DRAIN_TIMEOUT_S,
        Ok(s) if s.is_empty() => DEFAULT_DRAIN_TIMEOUT_S,
        Ok(s) => match s.parse::<f64>() {
            Ok(v) if !v.is_finite() => {
                tracing::warn!(
                    "Non-finite {}={:?}; using default {:.1}s",
                    DRAIN_TIMEOUT_ENV,
                    s,
                    DEFAULT_DRAIN_TIMEOUT_S
                );
                DEFAULT_DRAIN_TIMEOUT_S
            }
            Ok(v) if v < 0.0 => {
                tracing::warn!("Negative {}={:?}; clamping to 0", DRAIN_TIMEOUT_ENV, s);
                0.0
            }
            Ok(v) => v,
            Err(_) => {
                tracing::warn!(
                    "Invalid {}={:?}; using default {:.1}s",
                    DRAIN_TIMEOUT_ENV,
                    s,
                    DEFAULT_DRAIN_TIMEOUT_S
                );
                DEFAULT_DRAIN_TIMEOUT_S
            }
        },
    }
}

/// Read the post-signal shutdown deadline from
/// `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` (matching `dynamo_runtime::Worker`).
/// On expiry the worker hard-exits with code 911 — same contract as the
/// upstream `worker.execute` flow we bypass. Defaults are imported from
/// `dynamo_runtime::worker` so a default change there propagates here
/// without manual sync.
fn graceful_shutdown_timeout() -> Duration {
    use dynamo_runtime::config::environment_names::worker as env_worker;
    use dynamo_runtime::worker::{
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG, DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE,
    };

    let default = if cfg!(debug_assertions) {
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
    } else {
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE
    };

    let value = std::env::var(env_worker::DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT).ok();
    let secs = graceful_shutdown_timeout_secs(value.as_deref(), default);
    Duration::from_secs(secs)
}

fn graceful_shutdown_timeout_secs(value: Option<&str>, default: u64) -> u64 {
    value
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(default)
}

/// Compose the post-signal shutdown deadline from the drain+cleanup
/// timeout and the grace-period sleep that precedes them.
///
/// The grace sleep is a fixed wait (not a hang risk), so reserving its
/// duration on top of `timeout` ensures the drain wait and the close of
/// the connection always get the full timeout budget regardless of
/// how the operator configures the grace period. Without this reserve,
/// a grace period equal to the timeout (the debug default — both 5s)
/// consumes the whole budget and the deadline expires before drain or
/// cleanup get scheduled.
fn shutdown_deadline(timeout: Duration, grace_secs: f64) -> Duration {
    let grace = if grace_secs > 0.0 {
        Duration::from_secs_f64(grace_secs)
    } else {
        Duration::ZERO
    };
    timeout.saturating_add(grace)
}

/// Validate that `value` is a JSON object and stamp the canary marker on
/// it. Returns `None` for non-object payloads (logs a warning) so the
/// canary stays disabled rather than being registered with an invalid
/// shape. The payload reaches the engine with the marker set, so the engine
/// can tell a probe from a request.
fn stamp_canary_marker(mut value: serde_json::Value) -> Option<serde_json::Value> {
    let Some(obj) = value.as_object_mut() else {
        tracing::warn!(
            ?value,
            "health_check_payload override is not a JSON object; canary disabled"
        );
        return None;
    };
    obj.insert(
        crate::engine::HEALTH_CHECK_KEY.to_string(),
        serde_json::Value::Bool(true),
    );
    Some(value)
}

/// The canary payload of the operator for a worker with these settings, with
/// the canary marker: the payload of the worker settings, or the one of
/// `DYN_HEALTH_CHECK_PAYLOAD` if the settings have none. `None` if the
/// operator set no payload, or one that is not a JSON object.
fn operator_canary_payload(config: &WorkerConfig) -> Option<serde_json::Value> {
    config
        .health_check_payload
        .clone()
        .or_else(load_health_check_payload_from_env)
        .and_then(stamp_canary_marker)
}

/// True if the runtime sends the canary of the operator to a worker with
/// these settings: its health check is on (`DYN_HEALTH_CHECK_ENABLED`), and
/// the operator set a canary payload.
pub(crate) fn operator_canary_runs(drt: &DistributedRuntime, config: &WorkerConfig) -> bool {
    drt.system_health().lock().health_check_enabled() && operator_canary_payload(config).is_some()
}

/// Read `DYN_HEALTH_CHECK_PAYLOAD` (JSON object or `@/path/to/file.json`).
/// Returns `None` when the env is unset or the value is invalid; an invalid
/// value logs a warning so it can't silently disable the canary.
fn load_health_check_payload_from_env() -> Option<serde_json::Value> {
    let raw = std::env::var(HEALTH_CHECK_PAYLOAD_ENV).ok();
    load_health_check_payload(raw.as_deref())
}

fn load_health_check_payload(raw: Option<&str>) -> Option<serde_json::Value> {
    let raw = raw.filter(|s| !s.is_empty())?;
    let parsed: Result<serde_json::Value, _> = if let Some(path) = raw.strip_prefix('@') {
        std::fs::read_to_string(path).map_or_else(
            |e| Err(format!("read {path}: {e}")),
            |s| serde_json::from_str(&s).map_err(|e| e.to_string()),
        )
    } else {
        serde_json::from_str(raw).map_err(|e| e.to_string())
    };
    match parsed {
        Ok(v) if v.is_object() => Some(v),
        Ok(_) => {
            tracing::warn!(
                env = HEALTH_CHECK_PAYLOAD_ENV,
                "value must be a JSON object"
            );
            None
        }
        Err(e) => {
            tracing::warn!(env = HEALTH_CHECK_PAYLOAD_ENV, error = %e, "parse failed");
            None
        }
    }
}

/// Read the grace-period seconds from `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS`,
/// matching the Python helper. Negative values clamp to 0.
fn grace_period_secs() -> f64 {
    let value = std::env::var(GRACE_PERIOD_ENV).ok();
    grace_period_secs_from(value.as_deref())
}

fn grace_period_secs_from(value: Option<&str>) -> f64 {
    match value {
        Some(s) if !s.is_empty() => match s.parse::<f64>() {
            Ok(v) if v >= 0.0 => v,
            Ok(_) => 0.0,
            Err(_) => {
                tracing::warn!(
                    "Invalid {}={:?}; using default {}",
                    GRACE_PERIOD_ENV,
                    s,
                    DEFAULT_GRACE_PERIOD_SECS
                );
                DEFAULT_GRACE_PERIOD_SECS
            }
        },
        _ => DEFAULT_GRACE_PERIOD_SECS,
    }
}

fn route_error_response(message: impl Into<String>) -> serde_json::Value {
    serde_json::json!({"status": "error", "message": message.into()})
}

fn engine_route_lifecycle_error(lifecycle: EngineRouteLifecycle) -> serde_json::Value {
    let state = match lifecycle {
        EngineRouteLifecycle::Starting => "starting",
        EngineRouteLifecycle::Running => "running",
        EngineRouteLifecycle::ShuttingDown => "shutting down",
    };
    route_error_response(format!(
        "engine administrative routes are unavailable while the worker is {state}"
    ))
}

fn engine_route_unavailable_response(
    lifecycle: EngineRouteLifecycle,
    shutdown: &CancellationToken,
) -> Option<serde_json::Value> {
    let lifecycle = if shutdown.is_cancelled() {
        EngineRouteLifecycle::ShuttingDown
    } else {
        lifecycle
    };
    (lifecycle != EngineRouteLifecycle::Running).then(|| engine_route_lifecycle_error(lifecycle))
}

async fn acquire_engine_route_guard(
    route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_shutdown: &CancellationToken,
) -> Result<tokio::sync::OwnedRwLockReadGuard<EngineRouteLifecycle>, serde_json::Value> {
    let lifecycle = tokio::select! {
        biased;
        _ = route_shutdown.cancelled() => {
            return Err(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
        }
        lifecycle = route_lifecycle.read_owned() => lifecycle,
    };
    if let Some(response) = engine_route_unavailable_response(*lifecycle, route_shutdown) {
        Err(response)
    } else {
        Ok(lifecycle)
    }
}

#[derive(serde::Deserialize)]
struct ModelTaintUpdateRequest {
    taints: Vec<String>,
}

fn parse_model_taint_update_request(body: serde_json::Value) -> anyhow::Result<HashSet<String>> {
    if !body.is_object() {
        anyhow::bail!("request body must be a JSON object");
    }

    let request: ModelTaintUpdateRequest = serde_json::from_value(body)
        .map_err(|_| anyhow::anyhow!("'taints' must be a JSON array of strings"))?;
    if let Some(reserved) = request
        .taints
        .iter()
        .find(|taint| taint.starts_with(TOPOLOGY_TAINT_PREFIX))
    {
        anyhow::bail!("taint '{reserved}' uses reserved prefix '{TOPOLOGY_TAINT_PREFIX}'");
    }

    Ok(request.taints.into_iter().collect())
}

fn model_taint_update_callback(
    endpoint: dynamo_runtime::component::Endpoint,
    route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_shutdown: CancellationToken,
) -> EngineRouteCallback {
    Arc::new(move |body| {
        let endpoint = endpoint.clone();
        let route_lifecycle = route_lifecycle.clone();
        let route_shutdown = route_shutdown.clone();
        Box::pin(async move {
            let taints = parse_model_taint_update_request(body)?;
            let _lifecycle =
                match acquire_engine_route_guard(route_lifecycle, &route_shutdown).await {
                    Ok(lifecycle) => lifecycle,
                    Err(response) => return Ok(response),
                };
            tokio::select! {
                biased;
                _ = route_shutdown.cancelled() => {
                    return Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
                }
                result = update_model_taints(&endpoint, taints.clone()) => result?,
            }

            let mut response_taints: Vec<_> = taints.into_iter().collect();
            response_taints.sort();
            Ok(serde_json::json!({
                "status": "ok",
                "taints": response_taints,
            }))
        })
    })
}

/// What one [`reconcile_discovery`] did.
#[must_use]
enum Reconciled {
    /// Discovery was known to match; nothing was called.
    Unchanged,
    /// One register (`registered: true`) or unregister call succeeded;
    /// `is_registered` and worker health now match it.
    Changed { registered: bool },
    /// The call failed. `is_registered` is unknown, so the next reconcile
    /// makes the call again; worker health is as before.
    Failed {
        register: bool,
        error: anyhow::Error,
    },
    /// Engine routes are shutting down; nothing more is called. A call cut
    /// short leaves `is_registered` unknown.
    ShuttingDown,
}

/// Make discovery hold what the readiness of the entry asks for, with at most
/// one register or unregister call, which shutdown cancels. The caller holds
/// the discovery lock, so the decision reads the live readiness and no other
/// change runs meanwhile. Until the call succeeds, `is_registered` is
/// unknown: a call can fail after it took effect. The next reconcile then
/// makes the call again.
async fn reconcile_discovery(
    withdrawal: &mut Withdrawal,
    endpoint: &dynamo_runtime::component::Endpoint,
    route_shutdown: &CancellationToken,
) -> Reconciled {
    let register = withdrawal.is_engine_ready();
    if withdrawal.is_registered == Some(register) {
        return Reconciled::Unchanged;
    }
    withdrawal.is_registered = None;
    #[cfg(test)]
    let gate = withdrawal.discovery_gate.clone();
    let change = async {
        #[cfg(test)]
        let after_call = match &gate {
            Some(gate) => gate.before_call(register).await?,
            None => None,
        };
        if register {
            endpoint.register_endpoint_instance().await?;
        } else {
            endpoint.unregister_endpoint_instance().await?;
        }
        #[cfg(test)]
        DiscoveryGate::after_call(after_call).await?;
        anyhow::Ok(())
    };
    let result = tokio::select! {
        biased;
        _ = route_shutdown.cancelled() => return Reconciled::ShuttingDown,
        result = change => result,
    };
    match result {
        Ok(()) => {
            withdrawal.is_registered = Some(register);
            let health = if register {
                HealthStatus::Ready
            } else {
                HealthStatus::NotReady
            };
            set_worker_health(endpoint, health);
            Reconciled::Changed {
                registered: register,
            }
        }
        Err(error) => Reconciled::Failed { register, error },
    }
}

/// Keep discovery true to the readiness of the entry while engine routes run:
/// withdraw the serving endpoint while the engine takes no new requests and
/// register it again when it does. Requests already accepted keep running,
/// and the model card stays. Every decision is made by
/// [`reconcile_discovery`] under the discovery lock, on the live value. A
/// call that failed, or whose outcome is unknown, is made again every
/// [`READINESS_RETRY_INTERVAL`]. Returns once engine routes shut down, at
/// once for an entry that reports no readiness, or when the engine drops its
/// sender and the last call succeeded; a call that failed is retried first,
/// with the last value in force. Discovery then stays as it is.
async fn follow_engine_readiness(
    endpoint: &dynamo_runtime::component::Endpoint,
    route_lifecycle: &Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_mutation: &tokio::sync::Mutex<Withdrawal>,
    route_shutdown: &CancellationToken,
) {
    let mut readiness = {
        let withdrawal = tokio::select! {
            biased;
            _ = route_shutdown.cancelled() => return,
            withdrawal = route_mutation.lock() => withdrawal,
        };
        let Some(readiness) = withdrawal.readiness.clone() else {
            return;
        };
        readiness
    };
    tracing::info!("Following engine readiness");
    // The engine dropped its sender: the last value stays in force.
    let mut sender_gone = false;
    loop {
        if !sender_gone {
            // Every value sent so far is seen by the pass below, which reads
            // the live value under the lock; a value sent after this line
            // wakes `changed()` for another pass.
            readiness.mark_unchanged();
        }
        let failed = match reconcile_engine_readiness(
            endpoint,
            route_lifecycle,
            route_mutation,
            route_shutdown,
        )
        .await
        {
            Reconciled::ShuttingDown => return,
            Reconciled::Failed { .. } => true,
            Reconciled::Unchanged | Reconciled::Changed { .. } => false,
        };
        if sender_gone && !failed {
            // No value can change any more, and discovery matches the last
            // one: stop, and leave discovery as it is.
            return;
        }
        loop {
            let pass = tokio::select! {
                biased;
                _ = route_shutdown.cancelled() => return,
                changed = readiness.changed(), if !sender_gone => match changed {
                    Ok(()) => true,
                    // Every value was seen and the last call succeeded.
                    Err(_) if !failed => return,
                    // Keep retrying the failed call on its schedule.
                    Err(_) => {
                        sender_gone = true;
                        false
                    }
                },
                () = tokio::time::sleep(READINESS_RETRY_INTERVAL), if failed => true,
            };
            if pass {
                break;
            }
        }
    }
}

/// One pass of following the readiness of the entry: reconcile discovery
/// under the discovery lock, and log what changed. The worker runs the first
/// pass itself, before it says that it is ready.
async fn reconcile_engine_readiness(
    endpoint: &dynamo_runtime::component::Endpoint,
    route_lifecycle: &Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_mutation: &tokio::sync::Mutex<Withdrawal>,
    route_shutdown: &CancellationToken,
) -> Reconciled {
    let mut withdrawal = tokio::select! {
        biased;
        _ = route_shutdown.cancelled() => return Reconciled::ShuttingDown,
        withdrawal = route_mutation.lock() => withdrawal,
    };
    // A pass runs only once the routes are open, so closed routes mean
    // shutdown began.
    let Ok(_lifecycle) = acquire_engine_route_guard(route_lifecycle.clone(), route_shutdown).await
    else {
        return Reconciled::ShuttingDown;
    };
    let reconciled = reconcile_discovery(&mut withdrawal, endpoint, route_shutdown).await;
    match &reconciled {
        Reconciled::Changed { registered: true } => {
            tracing::info!("Engine takes new requests again; endpoint registered");
        }
        Reconciled::Changed { registered: false } => {
            tracing::info!(
                "Engine takes no new requests; endpoint withdrawn, finishing accepted requests"
            );
        }
        Reconciled::Failed { register, error } => {
            tracing::warn!(
                %error,
                ready = *register,
                "Could not follow engine readiness in discovery; retrying"
            );
        }
        Reconciled::Unchanged | Reconciled::ShuttingDown => {}
    }
    reconciled
}

/// Convenience shorthand for `DynamoError::builder().error_type(..).message(..).build()`.
fn err(error_type: ErrorType, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

/// Pick the `ModelType` to register with based on the worker's disaggregation
/// role. The prefill role is carried by `worker_type`; prefill workers expose
/// no OpenAI surface. They register the legacy `ModelType::Prefill` *marker*
/// bit (not a surface) so an OLD frontend, which detects prefill via that bit,
/// still routes disaggregated traffic during the cross-version rollout. A new
/// frontend ignores it and dispatches off `worker_type`.
///
/// Encode workers also expose no public OpenAI surface — they are reached
/// through encoder routing, not the frontend's public serving surface. They
/// register surface-less
/// (`ModelType::empty()`) so the discovery watcher registers them for
/// serving-readiness only and hides them from `/v1/models`; the role is
/// carried by `WorkerType::Encode`.
///
/// Everything else falls back to the parsed `endpoint_types`.
pub(crate) fn resolve_model_type(config: &WorkerConfig) -> Result<ModelType, DynamoError> {
    if config.disaggregation_mode.is_prefill() {
        return Ok(ModelType::Prefill);
    }
    if config.disaggregation_mode.is_encode() {
        return Ok(ModelType::empty());
    }
    parse_endpoint_types(&config.endpoint_types)
}

/// Derive the topology-readiness fields (`worker_type`, `needs`) for the
/// worker's disaggregation role. Prefill workers need a Decode peer, Decode
/// workers need a Prefill peer, Aggregated workers stand alone, and Encode
/// workers need either a Prefill+Decode pair or a single Aggregated peer.
///
/// `route_to_encoder` extends the `needs` of `Prefill`/`Aggregated` to
/// also require an `Encode` peer. Invalid combinations (`Decode` or
/// `Encode` with `route_to_encoder=true`) are rejected upstream in
/// `validate_route_to_encoder`; this function trusts that gate and only
/// applies the flag when it is meaningful.
pub(crate) fn resolve_worker_type_and_needs(
    config: &WorkerConfig,
) -> (WorkerType, Vec<Vec<WorkerType>>) {
    match config.disaggregation_mode {
        DisaggregationMode::Prefill => {
            let inner = if config.route_to_encoder {
                vec![WorkerType::Decode, WorkerType::Encode]
            } else {
                vec![WorkerType::Decode]
            };
            (WorkerType::Prefill, vec![inner])
        }
        DisaggregationMode::Decode => (WorkerType::Decode, vec![vec![WorkerType::Prefill]]),
        DisaggregationMode::Aggregated => {
            let needs = if config.route_to_encoder {
                vec![vec![WorkerType::Encode]]
            } else {
                Vec::new()
            };
            (WorkerType::Aggregated, needs)
        }
        DisaggregationMode::Encode => (
            WorkerType::Encode,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
        ),
    }
}

/// Validate that `route_to_encoder` is meaningful for the worker's
/// disaggregation role. Setting the flag on `Decode` or `Encode` is a
/// configuration bug: Decode reads KV cache from a Prefill peer and never
/// sees the encoder output (the dependency is transitive through Prefill),
/// while Encode is the producer of the encoder result and has nothing
/// upstream to route to.
fn validate_route_to_encoder(config: &WorkerConfig) -> Result<(), DynamoError> {
    if !config.route_to_encoder {
        return Ok(());
    }
    match config.disaggregation_mode {
        DisaggregationMode::Aggregated | DisaggregationMode::Prefill => Ok(()),
        DisaggregationMode::Decode | DisaggregationMode::Encode => Err(err(
            ErrorType::Backend(BackendError::InvalidArgument),
            format!(
                "--route-to-encoder is meaningful only for --disaggregation-mode \
                 agg|prefill; got '{}'. Decode workers consume KV cache from a \
                 Prefill peer (encoder dependency propagates transitively through \
                 Prefill); Encode workers are the producer of the encoder result.",
                config.disaggregation_mode
            ),
        )),
    }
}

fn parse_endpoint_types(s: &str) -> Result<ModelType, DynamoError> {
    let mut out = ModelType::empty();
    let mut any = false;
    for raw in s.split(',') {
        let t = raw.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        let flag = match t.as_str() {
            "chat" => ModelType::Chat,
            "completions" => ModelType::Completions,
            "embedding" | "embeddings" => ModelType::Embedding,
            "classify" => ModelType::Classify,
            "tensor" => ModelType::TensorBased,
            // The prefill role is declared via `worker_type` (driven by the
            // disaggregation mode), not as an endpoint type. Reject
            // "prefill" here — it never made sense as one.
            // Media-generation modalities, for an entry with the JSON payload.
            "images" | "image" => ModelType::Images,
            "videos" | "video" => ModelType::Videos,
            "audios" | "audio" => ModelType::Audios,
            other => {
                return Err(err(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    format!("unknown endpoint type '{other}'"),
                ));
            }
        };
        out |= flag;
        any = true;
    }
    if !any {
        return Err(err(
            ErrorType::Backend(BackendError::InvalidArgument),
            "endpoint_types cannot be empty",
        ));
    }
    Ok(out)
}

/// A tokens entry takes tokens: `model_input` must be `Tokens`.
pub(crate) fn validate_llm_model_input(model_input: ModelInput) -> Result<(), DynamoError> {
    if model_input == ModelInput::Tokens {
        return Ok(());
    }
    Err(err(
        ErrorType::Backend(BackendError::InvalidArgument),
        format!(
            "LLMEngine (token pipeline) requires ModelInput::Tokens; got '{}'. \
             Use a RawEngine for ModelInput::Text / Tensor.",
            model_input.as_str()
        ),
    ))
}

/// Build the model card of an entry from its description: the served name
/// ([`Description::served_name`]), the facts of the engine, and the worker
/// settings in `description.worker`.
pub(crate) async fn build_local_model(
    description: &Description,
) -> Result<LocalModel, DynamoError> {
    let config = &description.worker;
    let served_name = description.served_name().map(str::to_string);

    // Use the same effective setting for publisher setup and model metadata.
    let enable_local_indexer = config.effective_enable_local_indexer();

    // No token facts → all-`None` fields → no KV/DP/bootstrap hints.
    let tokens = description.tokens.clone().unwrap_or_default();

    // Publish the disaggregated bootstrap endpoint when the engine
    // reported one. Only meaningful for prefill workers — decode/agg
    // engines leave both fields `None`. The frontend's `PrefillRouter`
    // reads this from `model_manager.prefill_worker_info(...)` to
    // take its optimised "Bootstrap path" (route decode concurrent with
    // prefill instead of waiting for prefill to drain).
    let disaggregated_endpoint = match (&tokens.bootstrap_host, tokens.bootstrap_port) {
        (Some(host), Some(port)) => {
            tracing::info!(
                bootstrap_host = %host,
                bootstrap_port = port,
                "Publishing disaggregated_endpoint for prefill worker"
            );
            Some(DisaggregatedEndpoint {
                bootstrap_host: Some(host.clone()),
                bootstrap_port: Some(port),
            })
        }
        _ => None,
    };

    let mut runtime_data = description.runtime_data.clone();
    if config.route_to_encoder {
        runtime_data.insert(
            "encoder_result_handoff".to_string(),
            serde_json::Value::Bool(true),
        );
    }
    if let Some(default_thinking_mode) = config.default_thinking_mode.as_deref() {
        runtime_data.insert(
            "default_thinking_mode".to_string(),
            serde_json::json!(default_thinking_mode),
        );
    }

    let mut rt_cfg = ModelRuntimeConfig {
        context_length: tokens.context_length,
        total_kv_blocks: tokens.total_kv_blocks,
        max_num_seqs: tokens.max_num_seqs,
        max_num_batched_tokens: tokens.max_num_batched_tokens,
        max_gpu_lora_count: tokens.max_gpu_lora_count,
        data_parallel_size: tokens.data_parallel_size.unwrap_or(1),
        data_parallel_start_rank: tokens.data_parallel_start_rank.unwrap_or(0),
        enable_eagle: tokens.enable_eagle,
        tool_call_parser: config.tool_call_parser.clone(),
        reasoning_parser: config.reasoning_parser.clone(),
        exclude_tools_when_tool_choice_none: config.exclude_tools_when_tool_choice_none,
        structural_tag: config.structural_tag.clone(),
        enable_local_indexer,
        kv_state_endpoint: config.kv_state_endpoint.clone(),
        disaggregated_endpoint,
        runtime_data,
        ..ModelRuntimeConfig::default()
    };

    crate::topology::apply_topology_config(&mut rt_cfg).await?;

    let mut builder = LocalModelBuilder::default();
    builder
        .model_name(served_name)
        .model_aliases(description.model_aliases.clone())
        .kv_cache_block_size(tokens.kv_cache_block_size)
        .custom_template_path(config.custom_jinja_template.clone())
        .media_decoder(config.media_decoder.clone())
        .media_fetcher(config.media_fetcher.clone())
        .runtime_config(rt_cfg);

    // Resolve model_name to a local path. An empty string gives a name-only
    // card (no tokenizer/template).
    if !config.model_name.is_empty() {
        let source = config.model_name.clone();
        let local_path = if std::fs::exists(&source).map_err(|e| {
            err(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!("model path: {e}"),
            )
        })? {
            PathBuf::from(&source)
        } else {
            // Skip weights: the engine loaded them itself; the card needs only metadata.
            LocalModel::fetch(&source, true).await.map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::CannotConnect),
                    format!("fetch '{source}': {e}"),
                )
            })?
        };
        builder.model_path(local_path);
        builder.source_path(PathBuf::from(source));
    }

    builder.build().await.map_err(|e| {
        err(
            ErrorType::Backend(BackendError::Unknown),
            format!("build local model: {e}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connection::{self, HostKind, TokenDescription};
    use crate::host::accept::accept;
    use crate::host::hosted::connect_with_limit;
    use crate::testing::{FAKE_MODEL, FakeEntry, FakePlugin};

    #[test]
    fn model_taint_update_request_deserializes_and_deduplicates() {
        let taints = parse_model_taint_update_request(serde_json::json!({
            "taints": ["capacity/fast", "capacity/fast", "region/west"]
        }))
        .unwrap();

        assert_eq!(
            taints,
            HashSet::from(["capacity/fast".to_string(), "region/west".to_string(),])
        );
    }

    #[test]
    fn model_taint_update_request_rejects_invalid_payloads() {
        let cases = [
            (serde_json::json!([]), "request body must be a JSON object"),
            (
                serde_json::json!({}),
                "'taints' must be a JSON array of strings",
            ),
            (
                serde_json::json!({"taints": "fast"}),
                "'taints' must be a JSON array of strings",
            ),
            (
                serde_json::json!({"taints": [1]}),
                "'taints' must be a JSON array of strings",
            ),
        ];

        for (body, expected) in cases {
            let error = parse_model_taint_update_request(body).unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn model_taint_update_request_rejects_reserved_topology_taints() {
        let error = parse_model_taint_update_request(serde_json::json!({
            "taints": ["dynamo.topology/zone=west"]
        }))
        .unwrap_err();

        assert_eq!(
            error.to_string(),
            "taint 'dynamo.topology/zone=west' uses reserved prefix 'dynamo.topology/'"
        );
    }

    fn error_type_of(result: Result<ModelType, DynamoError>) -> ErrorType {
        result.unwrap_err().error_type()
    }

    #[test]
    fn parse_endpoint_types_happy_path() {
        let got = parse_endpoint_types("chat,completions").unwrap();
        assert_eq!(got, ModelType::Chat | ModelType::Completions);
    }

    #[test]
    fn parse_endpoint_types_single() {
        assert_eq!(parse_endpoint_types("chat").unwrap(), ModelType::Chat);
        assert_eq!(
            parse_endpoint_types("completions").unwrap(),
            ModelType::Completions
        );
        assert_eq!(
            parse_endpoint_types("classify").unwrap(),
            ModelType::Classify
        );
        assert_eq!(
            parse_endpoint_types("embedding").unwrap(),
            ModelType::Embedding
        );
    }

    #[test]
    fn parse_endpoint_types_trims_and_lowercases() {
        let got = parse_endpoint_types("  Chat , COMPLETIONS  ").unwrap();
        assert_eq!(got, ModelType::Chat | ModelType::Completions);
    }

    #[test]
    fn parse_endpoint_types_rejects_empty() {
        assert_eq!(
            error_type_of(parse_endpoint_types("")),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(
            error_type_of(parse_endpoint_types("   ,  ")),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    #[test]
    fn parse_endpoint_types_rejects_unknown() {
        let e = parse_endpoint_types("chat,bogus").unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("bogus"));
    }

    #[test]
    fn validate_model_input_llm_accepts_tokens() {
        validate_llm_model_input(ModelInput::Tokens).unwrap();
    }

    #[test]
    fn validate_model_input_llm_rejects_text_and_tensor() {
        for input in [ModelInput::Text, ModelInput::Tensor] {
            let e = validate_llm_model_input(input).unwrap_err();
            assert_eq!(
                e.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert!(e.to_string().contains(input.as_str()));
        }
    }

    #[tokio::test]
    async fn build_local_model_carries_runtime_parser_settings() {
        let config = WorkerConfig {
            tool_call_parser: Some("kimi_k2".to_string()),
            reasoning_parser: Some("kimi_k25".to_string()),
            default_thinking_mode: Some("disabled".to_string()),
            exclude_tools_when_tool_choice_none: false,
            enable_local_indexer: false,
            kv_state_endpoint: Some(EndpointId::from("dynamo/kv-state/events")),
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let mut description = Description::new("nvidia/Kimi-K2.5-NVFP4", config);
        description.runtime_data = [(
            "sglang_worker_group_id".to_string(),
            serde_json::json!("group-a"),
        )]
        .into();
        description.tokens = Some(TokenDescription {
            context_length: Some(32_768),
            total_kv_blocks: Some(100),
            max_num_seqs: Some(16),
            max_num_batched_tokens: Some(8192),
            max_gpu_lora_count: Some(8),
            enable_eagle: true,
            ..Default::default()
        });

        let local_model = build_local_model(&description).await.unwrap();
        let runtime_config = local_model.runtime_config();

        assert_eq!(runtime_config.context_length, Some(32_768));
        assert_eq!(runtime_config.total_kv_blocks, Some(100));
        assert_eq!(runtime_config.max_num_seqs, Some(16));
        assert_eq!(runtime_config.max_num_batched_tokens, Some(8192));
        assert_eq!(runtime_config.max_gpu_lora_count, Some(8));
        assert!(runtime_config.enable_eagle);
        assert_eq!(runtime_config.tool_call_parser.as_deref(), Some("kimi_k2"));
        assert_eq!(runtime_config.reasoning_parser.as_deref(), Some("kimi_k25"));
        assert_eq!(
            runtime_config
                .runtime_data
                .get("default_thinking_mode")
                .and_then(|value| value.as_str()),
            Some("disabled")
        );
        assert_eq!(
            runtime_config
                .runtime_data
                .get("encoder_result_handoff")
                .and_then(|value| value.as_bool()),
            Some(true)
        );
        assert!(!runtime_config.exclude_tools_when_tool_choice_none);
        assert!(!runtime_config.enable_local_indexer);
        assert_eq!(
            runtime_config.kv_state_endpoint,
            Some(EndpointId::from("dynamo/kv-state/events"))
        );
        assert_eq!(
            runtime_config
                .runtime_data
                .get("sglang_worker_group_id")
                .and_then(|value| value.as_str()),
            Some("group-a")
        );
    }

    #[tokio::test]
    async fn build_local_model_carries_media_configuration() {
        // The worker settings name no model files, so the card is built from
        // the name alone.
        let config = WorkerConfig {
            media_decoder: Some(MediaDecoder::default()),
            media_fetcher: Some(MediaFetcher::default()),
            ..WorkerConfig::default()
        };
        let mut description = Description::new("media-config-test", config);
        description.model_aliases = vec!["media-alias".to_string()];

        let local_model = build_local_model(&description)
            .await
            .expect("name-only model with media config must build");

        assert!(local_model.card().media_decoder.is_some());
        assert!(local_model.card().media_fetcher.is_some());
        assert_eq!(local_model.card().aliases, ["media-alias"]);
    }

    /// A weights-free HF cache is enough to register: the engine loads weights itself.
    #[tokio::test]
    #[serial_test::serial]
    async fn build_local_model_uses_weights_free_hf_cache() {
        use dynamo_runtime::config::environment_names::model::huggingface;

        // hf-hub cache layout whose snapshot is the metadata-only fixture.
        let cache = tempfile::TempDir::new().unwrap();
        let repo = cache.path().join("models--test-org--weights-free");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots")).unwrap();
        std::fs::write(repo.join("refs/main"), "rev").unwrap();
        std::os::unix::fs::symlink(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
            ),
            repo.join("snapshots/rev"),
        )
        .unwrap();

        let config = WorkerConfig {
            model_name: "test-org/weights-free".to_string(),
            ..WorkerConfig::default()
        };
        let description = Description::new("", config);
        temp_env::async_with_vars(
            [
                (huggingface::HF_HUB_CACHE, cache.path().to_str()),
                // Offline mode accepts a weights-free cache even without the fix.
                (huggingface::HF_HUB_OFFLINE, None),
                (huggingface::HF_ENDPOINT, Some("http://127.0.0.1:9")),
            ],
            build_local_model(&description),
        )
        .await
        .expect("a weights-free cache must be enough to register");
    }

    #[test]
    fn resolve_model_type_aggregated_uses_endpoint_types() {
        let config = WorkerConfig {
            endpoint_types: "chat,completions".to_string(),
            disaggregation_mode: DisaggregationMode::Aggregated,
            ..WorkerConfig::default()
        };
        assert_eq!(
            resolve_model_type(&config).unwrap(),
            ModelType::Chat | ModelType::Completions,
        );
    }

    #[test]
    fn resolve_model_type_decode_uses_endpoint_types() {
        // Decode workers register with the chat/completions surface; only
        // prefill workers short-circuit to an empty ModelType (their role
        // is carried by WorkerType::Prefill instead).
        let config = WorkerConfig {
            endpoint_types: "chat".to_string(),
            disaggregation_mode: DisaggregationMode::Decode,
            ..WorkerConfig::default()
        };
        assert_eq!(resolve_model_type(&config).unwrap(), ModelType::Chat);
    }

    #[test]
    fn resolve_model_type_prefill_uses_prefill_marker() {
        // The operator may have left endpoint_types at the default
        // "chat,completions"; --disaggregation-mode prefill forces the
        // ModelType to the legacy Prefill marker bit (no OpenAI surface) — the
        // prefill role is declared on `worker_type`, and the marker is
        // dual-emitted so an old frontend still detects it. It must expose no
        // OpenAI surface.
        let config = WorkerConfig {
            endpoint_types: "chat,completions".to_string(),
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        };
        let mt = resolve_model_type(&config).unwrap();
        assert_eq!(mt, ModelType::Prefill);
        assert!(mt.supports_prefill());
        assert!(!mt.supports_chat());
        assert!(!mt.supports_completions());
    }

    #[test]
    fn resolve_model_type_encode_is_surface_less() {
        // Encode workers expose no public OpenAI surface: they are reached
        // through encoder routing, not the frontend. --disaggregation-mode encode
        // forces ModelType::empty() (even when endpoint_types is left at the
        // "chat,completions" default) so the discovery watcher registers them
        // for serving-readiness only and hides them from /v1/models. The role
        // is carried by WorkerType::Encode + topology needs at the discovery
        // layer.
        let config = WorkerConfig {
            endpoint_types: "chat,completions".to_string(),
            disaggregation_mode: DisaggregationMode::Encode,
            ..WorkerConfig::default()
        };
        let mt = resolve_model_type(&config).unwrap();
        assert_eq!(mt, ModelType::empty());
        assert!(mt.is_empty());
        assert!(!mt.supports_chat());
        assert!(!mt.supports_completions());
    }

    // -------------------------------------------------------------------
    // resolve_worker_type_and_needs: one test per row of the topology table
    // -------------------------------------------------------------------

    #[test]
    fn topology_aggregated_no_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Aggregated,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Aggregated);
        assert!(needs.is_empty());
    }

    #[test]
    fn topology_aggregated_with_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Aggregated,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Aggregated);
        assert_eq!(needs, vec![vec![WorkerType::Encode]]);
    }

    #[test]
    fn topology_prefill_no_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Prefill);
        assert_eq!(needs, vec![vec![WorkerType::Decode]]);
    }

    #[test]
    fn topology_prefill_with_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Prefill);
        assert_eq!(needs, vec![vec![WorkerType::Decode, WorkerType::Encode]]);
    }

    #[test]
    fn topology_decode_ignores_route_to_encoder_flag_in_needs() {
        // route_to_encoder=true on Decode is rejected by
        // validate_route_to_encoder; resolve_worker_type_and_needs only
        // sees the flag false case in production. But sanity-check that
        // even if it leaks through (e.g. internal callers bypassing the
        // validator), Decode's needs don't grow an encoder leg.
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Decode,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Decode);
        assert_eq!(needs, vec![vec![WorkerType::Prefill]]);
    }

    #[test]
    fn topology_encode_has_two_alternative_needs() {
        // Encode: needs `[[Prefill, Decode], [Aggregated]]` (DNF).
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Encode,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Encode);
        assert_eq!(
            needs,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
        );
    }

    // -------------------------------------------------------------------
    // validate_route_to_encoder: one test per row of the rejection table
    // -------------------------------------------------------------------

    #[test]
    fn validate_route_to_encoder_accepts_aggregated_and_prefill_when_true() {
        for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Prefill] {
            let cfg = WorkerConfig {
                disaggregation_mode: mode,
                route_to_encoder: true,
                ..WorkerConfig::default()
            };
            validate_route_to_encoder(&cfg).unwrap_or_else(|e| {
                panic!("route_to_encoder=true should be accepted for {mode}; got {e}")
            });
        }
    }

    #[test]
    fn validate_route_to_encoder_rejects_decode_when_true() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Decode,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let e = validate_route_to_encoder(&cfg).unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("decode"), "msg = {e}");
    }

    #[test]
    fn validate_route_to_encoder_rejects_encode_when_true() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Encode,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let e = validate_route_to_encoder(&cfg).unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("encode"), "msg = {e}");
    }

    #[test]
    fn validate_route_to_encoder_accepts_any_mode_when_false() {
        for mode in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
            DisaggregationMode::Encode,
        ] {
            let cfg = WorkerConfig {
                disaggregation_mode: mode,
                route_to_encoder: false,
                ..WorkerConfig::default()
            };
            validate_route_to_encoder(&cfg).unwrap_or_else(|e| {
                panic!("route_to_encoder=false should be accepted for {mode}; got {e}")
            });
        }
    }

    // -------------------------------------------------------------------
    // effective_enable_local_indexer: Encode must force off
    // -------------------------------------------------------------------

    #[test]
    fn effective_enable_local_indexer_encode_force_disabled() {
        let cfg = WorkerConfig {
            enable_local_indexer: true,
            disaggregation_mode: DisaggregationMode::Encode,
            ..WorkerConfig::default()
        };
        assert!(!cfg.effective_enable_local_indexer());
    }

    #[tokio::test]
    async fn build_local_model_decode_keeps_local_indexer() {
        let config = WorkerConfig {
            enable_local_indexer: true,
            disaggregation_mode: DisaggregationMode::Decode,
            ..WorkerConfig::default()
        };
        let description = Description::new("test/model", config);

        let local_model = build_local_model(&description).await.unwrap();
        assert!(local_model.runtime_config().enable_local_indexer);
    }

    #[tokio::test]
    async fn build_local_model_aggregated_keeps_local_indexer() {
        let config = WorkerConfig {
            enable_local_indexer: true,
            disaggregation_mode: DisaggregationMode::Aggregated,
            ..WorkerConfig::default()
        };
        let description = Description::new("test/model", config);

        let local_model = build_local_model(&description).await.unwrap();
        assert!(local_model.runtime_config().enable_local_indexer);
    }

    #[tokio::test]
    async fn build_local_model_publishes_disaggregated_endpoint_when_engine_provides_it() {
        // A prefill entry gives its bootstrap host and port in the token
        // facts of its description; `build_local_model` must surface that on
        // the `ModelRuntimeConfig` so the frontend's PrefillRouter can take
        // its optimised Bootstrap path.
        let config = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        };
        let mut description = Description::new("test/model", config);
        description.tokens = Some(TokenDescription {
            bootstrap_host: Some("10.0.0.5".to_string()),
            bootstrap_port: Some(12345),
            ..Default::default()
        });

        let local_model = build_local_model(&description).await.unwrap();
        let endpoint = local_model
            .runtime_config()
            .disaggregated_endpoint
            .as_ref()
            .expect("disaggregated_endpoint must be published");
        assert_eq!(endpoint.bootstrap_host.as_deref(), Some("10.0.0.5"));
        assert_eq!(endpoint.bootstrap_port, Some(12345));
    }

    #[tokio::test]
    async fn build_local_model_skips_disaggregated_endpoint_when_engine_omits_it() {
        // Aggregated/decode workers don't have a bootstrap address —
        // a description with neither field must keep the
        // disaggregated_endpoint slot empty so the router doesn't try to
        // route prefill traffic to them.
        let description = Description::new("test/model", WorkerConfig::default());

        let local_model = build_local_model(&description).await.unwrap();
        assert!(
            local_model
                .runtime_config()
                .disaggregated_endpoint
                .is_none()
        );
    }

    // -------------------------------------------------------------------
    // The worker and its connection
    // -------------------------------------------------------------------

    fn sidecar_target(config: WorkerConfig) -> connection::EngineTarget {
        connection::EngineTarget::new("fake://engine", HostKind::Sidecar, config)
    }

    /// A worker for the one entry of a connection of `fake`, made as the
    /// runner makes it: `connect` under the time limit, the accept checks,
    /// then the entry and the connection go to the worker.
    pub(super) async fn fake_worker(fake: &FakePlugin, config: WorkerConfig) -> Worker {
        let connection = connect_with_limit(fake, &sidecar_target(config))
            .await
            .expect("the fake engine is up");
        let connection = HostedConnection::new(connection);
        let accepted = accept(HostKind::Sidecar, connection.entries())
            .unwrap_or_else(|rejection| panic!("the host rejects: {}", rejection.reason()));
        Worker::new(accepted.served, connection)
            .unwrap_or_else(|error| panic!("the worker refuses the entry: {error}"))
    }

    /// Prefill worker — only a prefill worker waits for a drain, so the
    /// drain-ordering tests must use this.
    fn prefill() -> WorkerConfig {
        WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        }
    }

    #[tokio::test]
    async fn a_worker_from_a_connection_starts_connected() {
        let fake = FakePlugin::new();
        let worker = fake_worker(&fake, WorkerConfig::default()).await;
        assert_eq!(worker.description.model, FAKE_MODEL);
        assert_eq!(worker.state, LifecycleState::Connected);
        assert_eq!(fake.connects(), 1);
        assert_eq!(fake.closes(), 0);
    }

    /// A `connect` that fails gives its error and no connection, so the host
    /// has nothing to close.
    #[tokio::test]
    async fn a_failed_connect_gives_its_error_and_nothing_to_close() {
        let fake = FakePlugin::new();
        fake.fail_next_connects([err(
            ErrorType::Backend(BackendError::EngineShutdown),
            "synthetic start failure",
        )]);

        let error = connect_with_limit(&fake, &sidecar_target(WorkerConfig::default()))
            .await
            .err()
            .expect("connect should fail");

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert!(error.to_string().contains("synthetic start failure"));
        assert_eq!(fake.connects(), 1);
        assert_eq!(fake.closes(), 0);
    }

    #[tokio::test]
    async fn cleanup_once_is_idempotent() {
        let fake = FakePlugin::new();
        let mut worker = fake_worker(&fake, WorkerConfig::default()).await;

        worker.cleanup_once().await;
        worker.cleanup_once().await;
        worker.cleanup_once().await;

        // `close` of the plugin runs at most once even though cleanup_once was
        // called three times — guards against native double-teardown hangs.
        assert_eq!(fake.closes(), 1);
        assert_eq!(worker.state, LifecycleState::Closed);
    }

    /// The worker serves the tokens payload: it refuses an entry with the
    /// frames or the JSON payload.
    #[tokio::test]
    async fn a_worker_for_an_entry_with_another_payload_is_an_invalid_argument() {
        for entry in [FakeEntry::frames(), FakeEntry::json()] {
            let fake = FakePlugin::new().with_entries([entry]);
            let connection = connect_with_limit(&fake, &sidecar_target(WorkerConfig::default()))
                .await
                .expect("the fake engine is up");
            let connection = HostedConnection::new(connection);
            let entry = connection.entries().remove(0);

            let error = Worker::new(entry, connection)
                .err()
                .expect("the worker must refuse the entry");

            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert!(error.to_string().contains(NOT_BUILT), "{error}");
        }
    }

    // -------------------------------------------------------------------
    // The order of the steps after the withdraw
    // -------------------------------------------------------------------

    use std::sync::Mutex as StdMutex;

    /// What the fake saw at the start of `close`.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct CloseSeen {
        /// The time of `close`, on the clock of tokio.
        pub(super) at: tokio::time::Instant,
        /// True if the calls token of the connection had fired.
        pub(super) calls_token_fired: bool,
    }

    /// Record what the fake sees at the start of `close`, from now on.
    pub(super) fn watch_close(
        fake: &FakePlugin,
        worker: &Worker,
    ) -> Arc<StdMutex<Option<CloseSeen>>> {
        let seen = Arc::new(StdMutex::new(None));
        let calls = worker.connection.calls_token();
        fake.at_close({
            let seen = seen.clone();
            move || {
                *seen.lock().unwrap() = Some(CloseSeen {
                    at: tokio::time::Instant::now(),
                    calls_token_fired: calls.is_cancelled(),
                });
            }
        });
        seen
    }

    /// The instant at which the calls token of the connection fires, on the
    /// clock of tokio.
    fn watch_calls_token(worker: &Worker) -> tokio::task::JoinHandle<tokio::time::Instant> {
        let calls = worker.connection.calls_token();
        tokio::spawn(async move {
            calls.cancelled().await;
            tokio::time::Instant::now()
        })
    }

    /// True if `after` is `expected`, with the room that the timer of a
    /// paused clock needs: it wakes on the next millisecond.
    fn is_about(after: Duration, expected: Duration) -> bool {
        after >= expected && after < expected + Duration::from_millis(5)
    }

    /// The shutdown timeout of the drain tests, in seconds. It leaves more
    /// room than `DRAIN` needs, so the drain budget is the configured value.
    const SHUTDOWN_TIMEOUT_SECS: u64 = 20;

    /// The prefill drain budget of the drain tests.
    const DRAIN: Duration = Duration::from_secs(7);

    /// Run `test` with the shutdown timeout and the prefill drain budget of
    /// the drain tests. The variables are process-global, so each test that
    /// uses this is serial.
    async fn with_drain_budget<F: std::future::Future>(test: F) -> F::Output {
        use dynamo_runtime::config::environment_names::worker as env_worker;

        temp_env::async_with_vars(
            [
                (
                    env_worker::DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT,
                    Some(SHUTDOWN_TIMEOUT_SECS.to_string()),
                ),
                (DRAIN_TIMEOUT_ENV, Some(DRAIN.as_secs().to_string())),
            ],
            test,
        )
        .await
    }

    #[tokio::test(start_paused = true)]
    #[serial_test::serial]
    async fn shutdown_steps_run_drain_before_cleanup() {
        // Use the explicit-grace helper so the grace period does not come
        // from the process-global env var.
        with_drain_budget(async {
            let fake = FakePlugin::new();
            let mut worker = fake_worker(&fake, prefill()).await;
            let closed = watch_close(&fake, &worker);
            let start = tokio::time::Instant::now();

            worker.run_engine_shutdown_steps_with_grace(0.0).await;

            assert_eq!(fake.order(), ["connect", "close"]);
            let closed = closed.lock().unwrap().expect("`close` must run");
            assert!(
                is_about(closed.at - start, DRAIN),
                "the drain wait must run before `close`: closed after {:?}",
                closed.at - start
            );
        })
        .await;
    }

    #[tokio::test(start_paused = true)]
    #[serial_test::serial]
    async fn shutdown_steps_skip_drain_for_non_prefill() {
        // Drain is prefill-only: an aggregated or a decode worker must go
        // straight to `close`, also when a drain budget is configured.
        with_drain_budget(async {
            for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Decode] {
                let fake = FakePlugin::new();
                let config = WorkerConfig {
                    disaggregation_mode: mode,
                    ..WorkerConfig::default()
                };
                let mut worker = fake_worker(&fake, config).await;
                let closed = watch_close(&fake, &worker);
                let start = tokio::time::Instant::now();

                worker.run_engine_shutdown_steps_with_grace(0.0).await;

                assert_eq!(fake.order(), ["connect", "close"]);
                let closed = closed.lock().unwrap().expect("`close` must run");
                assert!(
                    is_about(closed.at - start, Duration::ZERO),
                    "non-prefill workers must not wait for a drain ({mode}): closed after {:?}",
                    closed.at - start
                );
            }
        })
        .await;
    }

    /// The stop sequence after the withdraw: the grace period, for a prefill
    /// worker its drain budget, then `close`. The calls token fires only at
    /// `close`, so an open call runs on until then.
    #[tokio::test(start_paused = true)]
    #[serial_test::serial]
    async fn the_stop_steps_fire_the_calls_token_only_at_close() {
        const GRACE: Duration = Duration::from_secs(3);

        with_drain_budget(async {
            for (config, close_after) in [
                (WorkerConfig::default(), GRACE),
                (prefill(), GRACE + DRAIN),
            ] {
                let fake = FakePlugin::new();
                let mut worker = fake_worker(&fake, config).await;
                let closed = watch_close(&fake, &worker);
                let start = tokio::time::Instant::now();
                let calls_token_fired = watch_calls_token(&worker);

                worker
                    .run_engine_shutdown_steps_with_grace(GRACE.as_secs_f64())
                    .await;

                let closed = closed.lock().unwrap().expect("`close` must run");
                assert!(
                    is_about(closed.at - start, close_after),
                    "`close` must come after the waits: closed after {:?}",
                    closed.at - start
                );
                assert!(
                    closed.calls_token_fired,
                    "the calls token must fire before `close` of the plugin"
                );
                let fired_after = calls_token_fired.await.unwrap() - start;
                assert!(
                    is_about(fired_after, close_after),
                    "the calls token must not fire before the waits end: fired after {fired_after:?}"
                );
                assert_eq!(fake.closes(), 1);
                assert_eq!(worker.state, LifecycleState::Closed);
            }
        })
        .await;
    }

    /// The loss sequence after the withdraw: the calls token fires at once,
    /// then the grace period, then `close`. A prefill worker waits for no
    /// drain: the engine is gone.
    #[tokio::test(start_paused = true)]
    #[serial_test::serial]
    async fn the_loss_steps_fire_the_calls_token_then_wait_then_close() {
        const GRACE: Duration = Duration::from_secs(3);

        with_drain_budget(async {
            for config in [WorkerConfig::default(), prefill()] {
                let fake = FakePlugin::new();
                let mut worker = fake_worker(&fake, config).await;
                let closed = watch_close(&fake, &worker);
                let start = tokio::time::Instant::now();
                let calls_token_fired = watch_calls_token(&worker);

                worker
                    .run_engine_loss_steps_with_grace(GRACE.as_secs_f64())
                    .await;

                let fired_after = calls_token_fired.await.unwrap() - start;
                assert!(
                    is_about(fired_after, Duration::ZERO),
                    "the open calls must end before the grace period: the calls token fired after {fired_after:?}"
                );
                let closed = closed.lock().unwrap().expect("`close` must run");
                assert!(
                    is_about(closed.at - start, GRACE),
                    "`close` must come after the grace period and no drain wait: closed after {:?}",
                    closed.at - start
                );
                assert_eq!(fake.order(), ["connect", "close"]);
                assert_eq!(fake.closes(), 1);
                assert_eq!(worker.state, LifecycleState::Closed);
            }
        })
        .await;
    }

    /// The steps after the withdraw are the loss sequence when the
    /// connection reported its loss, and the stop sequence otherwise.
    #[tokio::test(start_paused = true)]
    #[serial_test::serial]
    async fn the_shutdown_steps_follow_the_loss_of_the_connection() {
        const GRACE: Duration = Duration::from_secs(3);

        temp_env::async_with_vars([(GRACE_PERIOD_ENV, Some("3"))], async {
            for (is_lost, fires_after) in [(true, Duration::ZERO), (false, GRACE)] {
                let fake = FakePlugin::new();
                let mut worker = fake_worker(&fake, WorkerConfig::default()).await;
                let closed = watch_close(&fake, &worker);
                let start = tokio::time::Instant::now();
                let calls_token_fired = watch_calls_token(&worker);
                if is_lost {
                    worker.engine_lost.cancel();
                }

                worker.run_engine_shutdown_steps().await;

                let fired_after = calls_token_fired.await.unwrap() - start;
                assert!(
                    is_about(fired_after, fires_after),
                    "lost: {is_lost}; the calls token fired after {fired_after:?}"
                );
                let closed = closed.lock().unwrap().expect("`close` must run");
                assert!(is_about(closed.at - start, GRACE), "lost: {is_lost}");
                assert_eq!(fake.closes(), 1);
            }
        })
        .await;
    }

    #[test]
    fn grace_period_default_when_unset() {
        assert_eq!(grace_period_secs_from(None), DEFAULT_GRACE_PERIOD_SECS);
    }

    #[test]
    fn grace_period_parses_valid_value() {
        assert_eq!(grace_period_secs_from(Some("2.5")), 2.5);
    }

    #[test]
    fn grace_period_clamps_negative_to_zero() {
        assert_eq!(grace_period_secs_from(Some("-1")), 0.0);
    }

    #[test]
    fn grace_period_falls_back_to_default_on_parse_error() {
        assert_eq!(
            grace_period_secs_from(Some("not-a-number")),
            DEFAULT_GRACE_PERIOD_SECS
        );
    }

    #[test]
    fn grace_period_treats_empty_as_unset() {
        assert_eq!(grace_period_secs_from(Some("")), DEFAULT_GRACE_PERIOD_SECS);
    }

    // -------------------------------------------------------------------
    // load_health_check_payload_from_env
    // -------------------------------------------------------------------

    #[test]
    fn health_check_payload_env_returns_object() {
        let got = load_health_check_payload(Some(r#"{"token_ids":[1]}"#)).unwrap();
        assert_eq!(got["token_ids"], serde_json::json!([1]));
    }

    #[test]
    fn health_check_payload_env_rejects_non_object() {
        assert!(load_health_check_payload(Some("[1,2,3]")).is_none());
    }

    // -------------------------------------------------------------------
    // stamp_canary_marker
    // -------------------------------------------------------------------

    #[test]
    fn stamp_canary_marker_injects_into_object() {
        let stamped = stamp_canary_marker(serde_json::json!({"token_ids": [1]})).unwrap();
        assert_eq!(
            stamped[crate::engine::HEALTH_CHECK_KEY],
            serde_json::json!(true)
        );
        assert_eq!(stamped["token_ids"], serde_json::json!([1]));
    }

    #[test]
    fn stamp_canary_marker_rejects_non_object() {
        assert!(stamp_canary_marker(serde_json::json!([1, 2, 3])).is_none());
        assert!(stamp_canary_marker(serde_json::json!(42)).is_none());
    }

    #[test]
    fn stamp_canary_marker_overrides_falsy_marker() {
        // An operator can't disarm the marker by setting it false in their override.
        let stamped =
            stamp_canary_marker(serde_json::json!({crate::engine::HEALTH_CHECK_KEY: false}))
                .unwrap();
        assert_eq!(
            stamped[crate::engine::HEALTH_CHECK_KEY],
            serde_json::json!(true)
        );
    }

    // -------------------------------------------------------------------
    // graceful_shutdown_timeout env-var parsing
    // -------------------------------------------------------------------

    fn expected_default_timeout_secs() -> u64 {
        if cfg!(debug_assertions) {
            dynamo_runtime::worker::DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
        } else {
            dynamo_runtime::worker::DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE
        }
    }

    #[test]
    fn shutdown_timeout_default_when_unset() {
        assert_eq!(
            graceful_shutdown_timeout_secs(None, expected_default_timeout_secs()),
            expected_default_timeout_secs()
        );
    }

    #[test]
    fn shutdown_timeout_parses_valid_value() {
        assert_eq!(
            graceful_shutdown_timeout_secs(Some("42"), expected_default_timeout_secs()),
            42
        );
    }

    #[test]
    fn shutdown_timeout_falls_back_to_default_on_parse_error() {
        assert_eq!(
            graceful_shutdown_timeout_secs(Some("not-a-number"), expected_default_timeout_secs()),
            expected_default_timeout_secs()
        );
    }

    #[test]
    fn shutdown_timeout_treats_empty_as_unset() {
        assert_eq!(
            graceful_shutdown_timeout_secs(Some(""), expected_default_timeout_secs()),
            expected_default_timeout_secs()
        );
    }

    // -------------------------------------------------------------------
    // shutdown_deadline composition + budget interaction with the grace
    // sleep. Regression coverage for the bug where deadline == timeout
    // and grace == timeout (the debug default) starves drain + cleanup.
    // -------------------------------------------------------------------

    #[test]
    fn shutdown_deadline_adds_grace_to_timeout() {
        assert_eq!(
            shutdown_deadline(Duration::from_secs(5), 5.0),
            Duration::from_secs(10)
        );
        assert_eq!(
            shutdown_deadline(Duration::from_secs(30), 0.0),
            Duration::from_secs(30)
        );
        assert_eq!(
            shutdown_deadline(Duration::from_secs(2), 0.5),
            Duration::from_millis(2_500)
        );
    }

    #[test]
    fn shutdown_deadline_clamps_negative_grace() {
        assert_eq!(
            shutdown_deadline(Duration::from_secs(5), -1.0),
            Duration::from_secs(5)
        );
    }

    /// Regression: with the buggy deadline (timeout only, no grace
    /// reserve), a grace period at or above the timeout consumes the
    /// whole budget and the drain wait + close never get scheduled. This is
    /// the default-env debug failure mode — DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
    /// (5) equals DEFAULT_GRACE_PERIOD_SECS (5.0), and the unregister
    /// network call (~ms-scale) tips sleep past the deadline. We use
    /// grace > timeout to model that real-world latency deterministically
    /// in virtual time.
    #[tokio::test(start_paused = true)]
    async fn timeout_alone_starves_drain_cleanup_when_grace_meets_timeout() {
        let fake = FakePlugin::new();
        let mut worker = fake_worker(&fake, WorkerConfig::default()).await;

        let timeout = Duration::from_secs(5);
        let grace = 5.1;

        // The pre-fix deadline (timeout, no grace reserve).
        let result =
            tokio::time::timeout(timeout, worker.run_engine_shutdown_steps_with_grace(grace)).await;
        assert!(
            result.is_err(),
            "buggy deadline must expire before the drain wait and close run"
        );

        assert_eq!(
            fake.order(),
            ["connect"],
            "the drain wait and close must not have been observed"
        );
    }

    /// The fix: deadline = timeout + grace. Same scenario as above —
    /// grace exceeding the raw timeout — but the drain wait and close now
    /// both complete because the grace sleep is reserved on top of the
    /// timeout budget.
    #[tokio::test(start_paused = true)]
    #[serial_test::serial]
    async fn shutdown_deadline_reserves_grace_so_drain_cleanup_complete() {
        with_drain_budget(async {
            let fake = FakePlugin::new();
            let mut worker = fake_worker(&fake, prefill()).await;
            let closed = watch_close(&fake, &worker);
            let start = tokio::time::Instant::now();

            let timeout = graceful_shutdown_timeout();
            assert_eq!(timeout, Duration::from_secs(SHUTDOWN_TIMEOUT_SECS));
            let grace = timeout.as_secs_f64() + 0.1;

            let deadline = shutdown_deadline(timeout, grace);
            let result =
                tokio::time::timeout(deadline, worker.run_engine_shutdown_steps_with_grace(grace))
                    .await;
            assert!(
                result.is_ok(),
                "fixed deadline must allow the drain wait + close to finish"
            );

            assert_eq!(fake.order(), ["connect", "close"]);
            let closed = closed.lock().unwrap().expect("`close` must run");
            assert!(
                closed.at - start >= Duration::from_secs_f64(grace) + DRAIN,
                "`close` must come after the grace period and the drain wait: closed after {:?}",
                closed.at - start
            );
        })
        .await;
    }

    // -------------------------------------------------------------------
    // RuntimeConfig env application
    // -------------------------------------------------------------------

    #[test]
    fn runtime_config_apply_to_env_writes_set_fields() {
        let cfg = RuntimeConfig {
            discovery_backend: Some("file".to_string()),
            request_plane: Some("tcp".to_string()),
            response_plane: Some("quic".to_string()),
            event_plane: Some("zmq".to_string()),
        };

        let mut applied = Vec::new();
        cfg.apply_with(|key, value| applied.push((key.to_string(), value.to_string())));
        assert_eq!(
            applied,
            vec![
                ("DYN_DISCOVERY_BACKEND".to_string(), "file".to_string()),
                ("DYN_REQUEST_PLANE".to_string(), "tcp".to_string()),
                ("DYN_RESPONSE_PLANE".to_string(), "quic".to_string()),
                ("DYN_EVENT_PLANE".to_string(), "zmq".to_string()),
            ]
        );
    }

    #[test]
    fn runtime_config_apply_to_env_leaves_unset_fields_untouched() {
        let cfg = RuntimeConfig {
            discovery_backend: Some("etcd".to_string()),
            request_plane: None,
            response_plane: None,
            event_plane: None,
        };

        let mut applied = Vec::new();
        cfg.apply_with(|key, value| applied.push((key.to_string(), value.to_string())));
        assert_eq!(
            applied,
            vec![("DYN_DISCOVERY_BACKEND".to_string(), "etcd".to_string())]
        );
    }
}

// Serving lifecycle tests on a real endpoint: the hold from the readiness of
// the entry, the administrative route, the stop sequence and the loss
// sequence. Process-local lifecycle tests run by default; only NATS-backed
// cases require `integration`.
#[cfg(test)]
mod handoff_and_lifecycle_tests {
    use super::tests::{CloseSeen, fake_worker, watch_close};
    use super::*;
    use crate::testing::{FakeEntry, FakePlugin};
    use dynamo_runtime::discovery::DiscoveryQuery;
    #[cfg(feature = "integration")]
    use dynamo_runtime::discovery::{DiscoveryInstance, DiscoverySpec};
    #[cfg(feature = "integration")]
    use dynamo_runtime::distributed_test_utils::create_test_drt_async;
    use std::sync::Mutex as StdMutex;
    use tokio::sync::Notify;

    #[tokio::test]
    #[serial_test::serial]
    async fn encode_ingress_releases_outputs_while_inference_admission_is_full() {
        use crate::engine::LLMEngineOutput;
        use dynamo_frontend_protocols::worker::FinishReason;
        use dynamo_runtime::pipeline::{
            InstanceSelector, PushRouter, PushRouterOptions, RouterMode, SingleIn,
        };
        use dynamo_runtime::protocols::{annotated::Annotated, maybe_error::MaybeError};
        use futures::StreamExt;

        struct OnlyWorker;
        impl InstanceSelector for OnlyWorker {
            fn reads_active_requests(&self) -> bool {
                false
            }
            fn select_instance(
                &self,
                ids: &[u64],
                _: &dyn Fn(u64) -> u64,
                _: &dyn Fn(u64) -> Option<dynamo_runtime::component::DeviceType>,
                _: bool,
            ) -> Option<u64> {
                assert_eq!(ids.len(), 1);
                ids.first().copied()
            }
        }

        // The process-wide TCP listener must outlive every runtime that uses it.
        const CHILD: &str = "DYNAMO_ENCODE_INGRESS_TEST";
        let test_name = concat!(
            module_path!(),
            "::encode_ingress_releases_outputs_while_inference_admission_is_full"
        )
        .split_once("::")
        .unwrap()
        .1;
        if std::env::var(CHILD).as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env(CHILD, test_name)
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("Encode admission subprocess must finish")
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stdout}\n{stderr}");
            assert!(
                stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
                "Encode admission subprocess must run its test: {stdout}\n{stderr}"
            );
            return;
        }

        fn request() -> PreprocessedRequest {
            PreprocessedRequest::builder()
                .model("producer".to_string())
                .token_ids(Vec::new())
                .stop_conditions(Default::default())
                .sampling_options(Default::default())
                .output_options(Default::default())
                .build()
                .unwrap()
        }

        temp_env::async_with_vars(
            [
                ("DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT", Some("1")),
                ("DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT", Some("0")),
                (GRACE_PERIOD_ENV, Some("0")),
            ],
            async {
                let endpoint = test_local_endpoint().await;
                // An encode entry whose release requests pass a full gate. An
                // inference call stays open; a release call ends with a stop
                // item.
                let fake = FakePlugin::new().with_entries([FakeEntry::tokens().describe(
                    |description| {
                        description.model = "producer".to_string();
                        description.release = ReleaseRule::EncoderResult;
                    },
                )]);
                fake.script_stream([Ok(LLMEngineOutput::stop())]);
                fake.hold_calls();
                // The calls that reached the engine: the ones that it holds
                // open and the ones that it answered.
                let calls = {
                    let fake = fake.clone();
                    move || fake.held() + fake.served()
                };
                let mut worker = fake_worker(
                    &fake,
                    WorkerConfig {
                        disaggregation_mode: DisaggregationMode::Encode,
                        ..WorkerConfig::default()
                    },
                )
                .await;
                let shutdown = CancellationToken::new();
                let serve = tokio::spawn({
                    let shutdown = shutdown.clone();
                    let endpoint = endpoint.clone();
                    async move { worker.serve_with_orchestrator(endpoint, shutdown).await }
                });
                let client = endpoint.client().await.unwrap();
                tokio::time::timeout(Duration::from_secs(5), async {
                    let mut instances = client.instance_source.as_ref().clone();
                    while instances.borrow_and_update().is_empty() {
                        instances.changed().await.unwrap();
                    }
                })
                .await
                .expect("Encode worker must register");
                let router =
                    PushRouter::<PreprocessedRequest, Annotated<LLMEngineOutput>>::from_client_with_options(
                        client,
                        RouterMode::RoundRobin,
                        PushRouterOptions {
                            selectors: Some(Arc::new(|_| Some(Arc::new(OnlyWorker)))),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap();
                let (cleanup, held) = router
                    .select_and_dispatch_with_pinned_route(SingleIn::new(request()))
                    .await
                    .unwrap();
                let refused = router.round_robin(SingleIn::new(request())).await;
                let error = match refused {
                    Err(error) => error.downcast::<DynamoError>().unwrap(),
                    Ok(mut stream) => tokio::time::timeout(Duration::from_secs(5), stream.next())
                        .await
                        .expect("ordinary inference must be rejected")
                        .unwrap()
                        .err()
                        .expect("ordinary inference cannot bypass admission"),
                };
                assert_eq!(calls(), 1, "inference was admitted: {error}");
                let mut release = request();
                release.encoder_result = Some(serde_json::json!({"ref": "producer-owned"}));
                release.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
                let mut stream = cleanup.dispatch(SingleIn::new(release)).await.unwrap();
                let ack = tokio::time::timeout(Duration::from_secs(5), stream.next())
                    .await
                    .expect("release must bypass the full Encode gate")
                    .unwrap();
                assert_eq!(ack.data.unwrap().finish_reason, Some(FinishReason::Stop));
                assert_eq!(calls(), 2);
                let refused = cleanup.dispatch(SingleIn::new(request())).await;
                let error = match refused {
                    Err(error) => error.downcast::<DynamoError>().unwrap(),
                    Ok(mut stream) => tokio::time::timeout(Duration::from_secs(5), stream.next())
                        .await
                        .expect("cleanup must not free the held inference permit")
                        .unwrap()
                        .err()
                        .expect("held inference still fills the gate"),
                };
                assert_eq!(calls(), 2, "inference was admitted: {error}");
                drop(stream);
                drop(held);
                shutdown.cancel();
                tokio::time::timeout(Duration::from_secs(10), serve)
                    .await
                    .expect("Encode worker must stop")
                    .unwrap()
                    .unwrap();
            },
        )
        .await;
    }

    /// Build a real serving `Endpoint` from a test DRT, mirroring how
    /// `run_inner` resolves namespace → component → endpoint.
    #[cfg(feature = "integration")]
    async fn test_endpoint() -> dynamo_runtime::component::Endpoint {
        let drt = create_test_drt_async().await;
        drt.namespace("handoff_ns")
            .unwrap()
            .component("handoff_comp")
            .unwrap()
            .endpoint("generate")
    }

    /// Build an endpoint with in-memory discovery and the local TCP request
    /// plane so lifecycle tests do not require an external NATS server.
    async fn test_local_endpoint() -> dynamo_runtime::component::Endpoint {
        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let config = dynamo_runtime::distributed::DistributedConfig::process_local();
        let drt = dynamo_runtime::DistributedRuntime::new(runtime, config)
            .await
            .unwrap();
        drt.namespace("lifecycle_ns")
            .unwrap()
            .component("lifecycle_comp")
            .unwrap()
            .endpoint("generate")
    }

    /// Regression: a known system URL could reach a worker during startup or
    /// change it after shutdown began; this test catches both at the
    /// registered engine-route boundary.
    #[tokio::test]
    async fn the_model_taint_route_rejects_outside_the_serving_lifecycle() {
        let endpoint = test_local_endpoint().await;
        let worker = fake_worker(&FakePlugin::new(), WorkerConfig::default()).await;
        worker.register_model_taint_update_route(&endpoint);
        let update = endpoint
            .drt()
            .engine_routes()
            .get(MODEL_TAINT_UPDATE_ROUTE)
            .unwrap();

        for expected_state in ["starting", "shutting down"] {
            let response = update(serde_json::json!({"taints": []})).await.unwrap();
            assert_eq!(response["status"], "error", "{response}");
            assert!(
                response["message"]
                    .as_str()
                    .is_some_and(|message| message.contains(expected_state)),
                "unexpected lifecycle response: {response}"
            );
            if expected_state == "starting" {
                worker.begin_engine_route_shutdown().await;
            }
        }
    }

    async fn serving_instances(endpoint: &dynamo_runtime::component::Endpoint) -> usize {
        let endpoint_id = endpoint.id();
        endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap()
            .len()
    }

    async fn wait_for_serving_instances(
        endpoint: &dynamo_runtime::component::Endpoint,
        expected: usize,
    ) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while serving_instances(endpoint).await != expected {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("discovery never reached {expected} serving instances"));
    }

    /// A serving worker whose entry reports readiness (`true` at first),
    /// registered in discovery.
    struct ReadinessWorker {
        endpoint: dynamo_runtime::component::Endpoint,
        worker: Worker,
        ready: tokio::sync::watch::Sender<bool>,
    }

    async fn readiness_worker() -> ReadinessWorker {
        readiness_worker_on(test_local_endpoint().await).await
    }

    async fn readiness_worker_on(endpoint: dynamo_runtime::component::Endpoint) -> ReadinessWorker {
        endpoint.register_endpoint_instance().await.unwrap();
        let (ready, readiness) = tokio::sync::watch::channel(true);
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens().with_readiness(readiness)]);
        let worker = fake_worker(&fake, WorkerConfig::default()).await;
        worker.activate_engine_routes().await;
        ReadinessWorker {
            endpoint,
            worker,
            ready,
        }
    }

    /// Follow the engine's readiness as a serving worker does, and let the
    /// follower take the receiver and make its first pass before returning.
    async fn start_following(w: &ReadinessWorker) -> tokio::task::JoinHandle<()> {
        let endpoint = w.endpoint.clone();
        let lifecycle = w.worker.engine_route_lifecycle.clone();
        let mutation = w.worker.engine_route_mutation.clone();
        let shutdown = w.worker.engine_route_shutdown.clone();
        let following = tokio::spawn(async move {
            follow_engine_readiness(&endpoint, &lifecycle, &mutation, &shutdown).await
        });
        settle(&w.worker).await;
        following
    }

    /// Let the follower act on what was sent or asked, then wait behind it for
    /// the discovery lock (granted in order), so a check after this sees its
    /// pass.
    async fn settle(worker: &Worker) {
        yield_to_others().await;
        drop(worker.engine_route_mutation.lock().await);
    }

    /// Wait, with a time limit, until a gate step or a held callback is
    /// reached, so a regression fails the test instead of hanging it.
    async fn wait_entered(entered: &Notify) {
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("the call never reached its hold");
    }

    /// Join a task, with a time limit, so a regression fails the test
    /// instead of hanging it.
    async fn join<T>(task: tokio::task::JoinHandle<T>, what: &str) -> T {
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap_or_else(|_| panic!("{what} never finished"))
            .unwrap()
    }

    /// Begin shutting down engine routes, with a time limit.
    async fn shut_down(worker: &Worker) {
        tokio::time::timeout(Duration::from_secs(5), worker.begin_engine_route_shutdown())
            .await
            .expect("shutdown never finished");
    }

    async fn install_gate(worker: &Worker, steps: Vec<GateStep>) -> Arc<DiscoveryGate> {
        let gate = DiscoveryGate::new(steps);
        worker.engine_route_mutation.lock().await.discovery_gate = Some(gate.clone());
        gate
    }

    /// A `Hold` step (before the call) and its two notifies.
    fn hold() -> (GateStep, Arc<Notify>, Arc<Notify>) {
        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let step = GateStep::Hold {
            entered: entered.clone(),
            release: release.clone(),
        };
        (step, entered, release)
    }

    /// A `HoldAfterCall` step (after the call took effect) and its two
    /// notifies.
    fn hold_after_call() -> (GateStep, Arc<Notify>, Arc<Notify>) {
        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let step = GateStep::HoldAfterCall {
            entered: entered.clone(),
            release: release.clone(),
        };
        (step, entered, release)
    }

    /// An endpoint whose discovery is the file store, which refuses to remove
    /// an instance that is not there.
    async fn file_store_endpoint(store: &std::path::Path) -> dynamo_runtime::component::Endpoint {
        let config = dynamo_runtime::distributed::DistributedConfig {
            discovery_backend: dynamo_runtime::distributed::DiscoveryBackend::KvStore(
                dynamo_runtime::storage::kv::Selector::File(store.to_path_buf()),
            ),
            ..dynamo_runtime::distributed::DistributedConfig::process_local()
        };
        let drt = dynamo_runtime::DistributedRuntime::new(
            dynamo_runtime::Runtime::from_current().unwrap(),
            config,
        )
        .await
        .unwrap();
        drt.namespace("lifecycle_ns")
            .unwrap()
            .component("lifecycle_comp")
            .unwrap()
            .endpoint("generate")
    }

    /// A follower already waiting for the discovery-mutation lock when shutdown
    /// begins never registers the worker, although readiness is back. (A
    /// serving `Worker` drops its follower before shutdown; this covers the
    /// lock and the shutdown token on their own.)
    #[tokio::test]
    async fn engine_readiness_registers_nothing_after_shutdown_begins() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(true);
        // The test runtime has one thread, so yielding runs the follower until
        // it waits for the held lock.
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(!following.is_finished());
        let shutdown = w.worker.begin_engine_route_shutdown();
        tokio::pin!(shutdown);
        // Shutdown cancels engine routes, then waits for the held lock.
        tokio::time::timeout(Duration::from_millis(50), &mut shutdown)
            .await
            .expect_err("shutdown waits for the held lock");
        drop(held);
        tokio::time::timeout(Duration::from_secs(1), shutdown)
            .await
            .expect("shutdown must not wait for following");
        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once shutdown begins")
            .unwrap();
        assert_eq!(serving_instances(&w.endpoint).await, 0);
    }

    /// The test runtime has one thread, so yielding runs the other tasks until
    /// each waits, for example for a held lock.
    async fn yield_to_others() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    /// Wait for the discovery lock behind the tasks already waiting for it
    /// (the lock is granted in order), then count the serving instances.
    fn probe_discovery(
        worker: &Worker,
        endpoint: &dynamo_runtime::component::Endpoint,
    ) -> tokio::task::JoinHandle<usize> {
        let mutation = worker.engine_route_mutation.clone();
        let endpoint = endpoint.clone();
        tokio::spawn(async move {
            let _held = mutation.lock().await;
            serving_instances(&endpoint).await
        })
    }

    /// The follower applies the readiness it reads under the lock, not a value
    /// that changed while it waited for the lock.
    #[tokio::test]
    async fn engine_readiness_never_applies_a_value_that_changed_while_it_waited() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(false);
        yield_to_others().await;
        w.ready.send_replace(true);
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await;
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            1,
            "following must not withdraw an engine whose latest readiness is true"
        );

        // Following still follows.
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness that turns "not ready" and back before the follower runs
    /// wakes it once, and it applies the latest value: the endpoint stays.
    #[tokio::test]
    async fn readiness_that_returns_before_the_follower_runs_keeps_the_endpoint() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(false);
        w.ready.send_replace(true);
        yield_to_others().await; // the follower waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            1,
            "following must apply the latest readiness, not one it replaced"
        );

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Several readiness changes before the follower runs end at the latest
    /// value, here "not ready", which withdraws the endpoint.
    #[tokio::test]
    async fn readiness_that_ends_not_ready_after_several_changes_withdraws() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(false);
        w.ready.send_replace(true);
        w.ready.send_replace(false);
        yield_to_others().await; // the follower waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            0,
            "following must apply the latest readiness"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// While the endpoint is out of discovery, several readiness changes in a
    /// row end at the latest value each time.
    #[tokio::test]
    async fn several_changes_while_withdrawn_end_at_the_latest_value() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;

        for (values, expected) in [([true, false, true], 1), ([false, true, false], 0)] {
            let held = w.worker.engine_route_mutation.lock().await;
            for value in values {
                w.ready.send_replace(value);
            }
            yield_to_others().await; // the follower waits first
            let probe = probe_discovery(&w.worker, &w.endpoint);
            yield_to_others().await; // the probe waits second
            drop(held);
            assert_eq!(
                join(probe, "the probe").await,
                expected,
                "following must apply the latest of {values:?}"
            );
        }

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness that returns while the follower's unregister is in flight
    /// gets another pass, which registers the endpoint again.
    #[tokio::test]
    async fn readiness_back_during_an_unregister_ends_registered() {
        let w = readiness_worker().await;
        let (first, first_entered, first_release) = hold();
        let (second, second_entered, second_release) = hold();
        let gate = install_gate(&w.worker, vec![first, second]).await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_entered(&first_entered).await; // the unregister is in flight
        w.ready.send_replace(true);
        first_release.notify_one();
        wait_entered(&second_entered).await; // another pass started a register
        second_release.notify_one();
        settle(&w.worker).await;

        assert_eq!(gate.attempts(), [false, true]);
        assert_eq!(serving_instances(&w.endpoint).await, 1);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness lost while the follower's register is in flight gets another
    /// pass, which withdraws the endpoint again.
    #[tokio::test]
    async fn readiness_lost_during_a_register_ends_withdrawn() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let (first, first_entered, first_release) = hold();
        let (second, second_entered, second_release) = hold();
        let gate = install_gate(&w.worker, vec![first, second]).await;

        w.ready.send_replace(true);
        wait_entered(&first_entered).await; // the register is in flight
        w.ready.send_replace(false);
        // The register lands: for a moment the endpoint is in while readiness
        // is "not ready".
        first_release.notify_one();
        wait_entered(&second_entered).await; // another pass started an unregister
        second_release.notify_one();
        settle(&w.worker).await;

        assert_eq!(gate.attempts(), [true, false]);
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower change that fails leaves discovery as it was, and the
    /// follower makes it again after the retry interval.
    #[tokio::test]
    async fn a_failed_follower_change_is_retried_until_discovery_matches() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        let following = start_following(&w).await;
        tokio::time::pause();

        w.ready.send_replace(false);
        settle(&w.worker).await;
        // Nothing went idle since the pause, so the retry timer has not fired.
        assert_eq!(gate.attempts(), [false]);
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "a failed unregister leaves the endpoint where it was"
        );

        // Virtual time: the runtime goes idle and the clock jumps to the
        // follower's retry timer.
        tokio::time::sleep(READINESS_RETRY_INTERVAL).await;
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [false, false]);
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower register that fails leaves the endpoint out of discovery,
    /// and the follower makes it again after the retry interval.
    #[tokio::test]
    async fn a_failed_follower_register_is_retried_until_discovery_matches() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        settle(&w.worker).await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        tokio::time::pause();

        w.ready.send_replace(true);
        settle(&w.worker).await;
        // Nothing went idle since the pause, so the retry timer has not fired.
        assert_eq!(gate.attempts(), [true]);
        assert_eq!(
            serving_instances(&w.endpoint).await,
            0,
            "a failed register leaves the endpoint where it was"
        );

        // Virtual time: the runtime goes idle and the clock jumps to the
        // follower's retry timer. No readiness change asks for the pass.
        tokio::time::sleep(READINESS_RETRY_INTERVAL).await;
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [true, true]);
        assert_eq!(serving_instances(&w.endpoint).await, 1);

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower change that took effect and then failed leaves discovery
    /// unknown, so the next pass makes its call even when readiness has
    /// already turned back.
    #[tokio::test]
    async fn a_change_that_took_effect_but_failed_is_made_again() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::FailAfterCall]).await;
        let following = start_following(&w).await;
        tokio::time::pause();

        w.ready.send_replace(false);
        settle(&w.worker).await; // the unregister took effect, then failed
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        // Readiness returns before the retry timer, as when vLLM's readiness
        // watch reconnects. Nothing goes idle, so only the change wakes the
        // follower.
        w.ready.send_replace(true);
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [false, true]);
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "a call whose outcome is unknown must be made again"
        );

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower register that took effect and then failed leaves discovery
    /// unknown, so readiness that goes right after still makes its
    /// unregister call.
    #[tokio::test]
    async fn a_register_that_took_effect_but_failed_is_withdrawn_again() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        settle(&w.worker).await;
        let gate = install_gate(&w.worker, vec![GateStep::FailAfterCall]).await;
        tokio::time::pause();

        w.ready.send_replace(true);
        settle(&w.worker).await; // the register took effect, then failed
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "the register took effect"
        );

        // Readiness goes before the retry timer. Nothing goes idle, so only
        // the change wakes the follower.
        w.ready.send_replace(false);
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [true, false]);
        assert_eq!(
            serving_instances(&w.endpoint).await,
            0,
            "an engine that is not ready must not stay in discovery"
        );

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness that returns after the follower's unregister took effect,
    /// while that call has not returned, gets another pass, which registers
    /// the endpoint again.
    #[tokio::test]
    async fn readiness_back_after_an_unregister_took_effect_ends_registered() {
        let w = readiness_worker().await;
        let (step, entered, release) = hold_after_call();
        let gate = install_gate(&w.worker, vec![step]).await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_entered(&entered).await; // the unregister took effect
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        w.ready.send_replace(true);
        release.notify_one();
        wait_for_serving_instances(&w.endpoint, 1).await;
        settle(&w.worker).await;

        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "the endpoint must not stay out while the engine serves"
        );
        assert_eq!(gate.attempts(), [false, true]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A second "not ready" value while the endpoint is already out of
    /// discovery does not remove it again, so following also works on a store
    /// that refuses to remove a missing instance.
    #[tokio::test]
    async fn a_repeated_not_ready_value_on_a_file_store_makes_no_second_discovery_call() {
        let store = tempfile::tempdir().unwrap();
        let w = readiness_worker_on(file_store_endpoint(store.path()).await).await;
        let gate = install_gate(&w.worker, Vec::new()).await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        settle(&w.worker).await;
        w.ready.send_replace(false);
        settle(&w.worker).await;
        assert_eq!(
            gate.attempts(),
            [false],
            "the second value must not remove the endpoint again"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [false, true]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
        w.endpoint.drt().shutdown();
    }

    /// An entry that drops its readiness sender while ready stops the
    /// following and leaves the endpoint in: the last value stays in force.
    #[tokio::test]
    async fn a_dropped_readiness_sender_while_ready_keeps_the_endpoint() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
        } = w;
        drop(ready);

        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once the sender drops")
            .unwrap();
        assert_eq!(serving_instances(&endpoint).await, 1);
        assert!(
            worker.engine_route_mutation.lock().await.is_engine_ready(),
            "the last value, ready, must stay in force"
        );
        worker.begin_engine_route_shutdown().await;
    }

    /// A sender dropped while the endpoint is withdrawn leaves it out: the
    /// last value, "not ready", stays in force.
    #[tokio::test]
    async fn a_dropped_readiness_sender_while_withdrawn_keeps_the_endpoint_out() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
        } = w;
        drop(ready);

        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once the sender drops")
            .unwrap();
        assert_eq!(serving_instances(&endpoint).await, 0);
        assert!(
            !worker.engine_route_mutation.lock().await.is_engine_ready(),
            "the last value, not ready, must stay in force"
        );
        worker.begin_engine_route_shutdown().await;
    }

    /// A value sent right before the sender drops is still applied before the
    /// following stops.
    #[tokio::test]
    async fn a_value_sent_just_before_the_sender_drops_is_applied() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
            ..
        } = w;
        ready.send_replace(false);
        drop(ready);

        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once the sender drops")
            .unwrap();
        assert_eq!(serving_instances(&endpoint).await, 0);
        worker.begin_engine_route_shutdown().await;
    }

    /// A sender dropped right after a failed call does not end the following
    /// at once: the follower retries the call on its schedule, with the last
    /// value in force, and stops only once it succeeds.
    #[tokio::test]
    async fn a_dropped_readiness_sender_after_a_failed_call_retries_it_first() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
            ..
        } = w;
        ready.send_replace(false);
        settle(&worker).await; // the follower's unregister fails
        assert_eq!(gate.attempts(), [false]);
        assert_eq!(serving_instances(&endpoint).await, 1);
        drop(ready);

        join(following, "the follower").await;
        assert_eq!(
            gate.attempts(),
            [false, false],
            "the failed unregister must be retried before following stops"
        );
        assert_eq!(serving_instances(&endpoint).await, 0);
        shut_down(&worker).await;
    }

    /// Shutdown during the follower's register cancels it: nothing registers.
    #[tokio::test]
    async fn shutdown_during_a_follower_register_registers_nothing() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let (step, entered, release) = hold();
        let gate = install_gate(&w.worker, vec![step]).await;

        w.ready.send_replace(true);
        wait_entered(&entered).await; // the register waits before discovery
        tokio::time::timeout(
            Duration::from_secs(1),
            w.worker.begin_engine_route_shutdown(),
        )
        .await
        .expect("shutdown must cancel the register in flight");
        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once shutdown begins")
            .unwrap();
        release.notify_one();
        yield_to_others().await;

        assert_eq!(gate.attempts(), [true]);
        assert_eq!(serving_instances(&w.endpoint).await, 0);
    }

    /// An entry that reports no readiness is not followed: following returns
    /// at once and the endpoint stays in discovery.
    #[tokio::test]
    async fn an_entry_with_no_readiness_is_not_followed() {
        let endpoint = test_local_endpoint().await;
        endpoint.register_endpoint_instance().await.unwrap();
        let worker = fake_worker(&FakePlugin::new(), WorkerConfig::default()).await;
        worker.activate_engine_routes().await;
        assert!(
            worker
                .engine_route_mutation
                .lock()
                .await
                .readiness
                .is_none()
        );

        tokio::time::timeout(
            Duration::from_secs(1),
            follow_engine_readiness(
                &endpoint,
                &worker.engine_route_lifecycle,
                &worker.engine_route_mutation,
                &worker.engine_route_shutdown,
            ),
        )
        .await
        .expect("following an entry with no readiness must return at once");
        assert_eq!(serving_instances(&endpoint).await, 1);
        worker.begin_engine_route_shutdown().await;
    }

    /// Assemble a worker whose entry has no canary and whose operator set no
    /// health-check payload, over the in-memory discovery runtime, and hand
    /// back the health handle the runtime's health route reads. With no
    /// payload there is no canary target, so the route resolves to whichever of
    /// the remaining branches the caller's environment selects.
    async fn payload_free_serving_worker() -> (
        dynamo_runtime::component::Endpoint,
        Arc<parking_lot::Mutex<dynamo_runtime::SystemHealth>>,
        Worker,
    ) {
        let endpoint = test_local_endpoint().await;
        let system_health = endpoint.drt().system_health();
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens()
            .describe(|description| description.model = "payload-free-mock".to_string())]);
        let worker = fake_worker(&fake, WorkerConfig::default()).await;
        (endpoint, system_health, worker)
    }

    async fn health_reaches(
        system_health: &Arc<parking_lot::Mutex<dynamo_runtime::SystemHealth>>,
        expected: bool,
    ) -> bool {
        for _ in 0..600 {
            if system_health.lock().get_health_status().0 == expected {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        false
    }

    /// `DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS` as the operator renders it on a
    /// worker base container. Selects the endpoint-health branch of
    /// `SystemHealth::get_health_status`; absent, the process-wide fallback
    /// branch runs instead, which is the shape a failover engine container gets.
    const WORKER_CONTAINER_ENDPOINT_HEALTH: &str = r#"["generate"]"#;

    /// Read the runtime's health route the way an orchestrator probe does, and
    /// return the two things a probe acts on: the HTTP status and the `status`
    /// field of the body.
    async fn probe_health_route(client: &reqwest::Client, url: &str) -> (u16, String) {
        let response = client
            .get(url)
            .send()
            .await
            .expect("health route must answer");
        let status = response.status().as_u16();
        let body: serde_json::Value = response
            .json()
            .await
            .expect("health route must return a JSON body");
        let reported = body["status"].as_str().unwrap_or_default().to_string();
        (status, reported)
    }

    async fn health_route_reaches(client: &reqwest::Client, url: &str, expected: u16) -> bool {
        for _ in 0..600 {
            if probe_health_route(client, url).await.0 == expected {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        false
    }

    /// Run `case` under each health-route shape the operator renders, so a
    /// readiness write that lands on only one layer of the cascade fails here.
    async fn with_each_health_route_shape<F, Fut>(case: F)
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        use dynamo_runtime::config::environment_names::runtime::system::DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS;

        for endpoint_health in [None, Some(WORKER_CONTAINER_ENDPOINT_HEALTH)] {
            temp_env::async_with_vars(
                [(DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS, endpoint_health)],
                case(),
            )
            .await;
        }
    }

    /// While the entry is not ready the endpoint is out of discovery, so
    /// readiness must be withdrawn with it and restored only once the
    /// endpoint is registered again.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_readiness_of_the_entry_tracks_health_with_discovery() {
        with_each_health_route_shape(readiness_tracks_health_case).await;
    }

    async fn readiness_tracks_health_case() {
        let w = readiness_worker().await;
        let system_health = w.endpoint.drt().system_health();
        set_worker_health(&w.endpoint, HealthStatus::Ready);
        let following = start_following(&w).await;
        assert!(system_health.lock().get_health_status().0);

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        settle(&w.worker).await;
        assert!(
            !system_health.lock().get_health_status().0,
            "an unregistered worker must not keep reporting ready"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        settle(&w.worker).await;
        assert!(
            system_health.lock().get_health_status().0,
            "a re-registered worker must report ready again"
        );

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// An entry that is not ready when following starts can be followed by a
    /// Ready write. The follower's first pass then withdraws the endpoint and
    /// sets health from what discovery holds.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_first_following_pass_sets_health_from_discovery() {
        with_each_health_route_shape(first_following_pass_health_case).await;
    }

    async fn first_following_pass_health_case() {
        let w = readiness_worker().await;
        let system_health = w.endpoint.drt().system_health();
        w.ready.send_replace(false);
        // Stands for a health write that comes before the first pass.
        set_worker_health(&w.endpoint, HealthStatus::Ready);
        assert!(system_health.lock().get_health_status().0);

        let following = start_following(&w).await;
        assert!(
            health_reaches(&system_health, false).await,
            "a withdrawn worker must not keep reporting ready"
        );
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// The canary-backed row: with verification enabled and a target registered,
    /// the return of readiness must not publish endpoint readiness on the
    /// worker's say-so. This is the one configuration where writing `Ready`
    /// straight to the endpoint layer would differ from deferring to
    /// `set_endpoint_registered`.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_readiness_flip_defers_to_the_canary_when_a_target_is_registered() {
        temp_env::async_with_vars(
            [("DYN_HEALTH_CHECK_ENABLED", Some("true"))],
            readiness_flip_defers_to_the_canary_case(),
        )
        .await;
    }

    async fn readiness_flip_defers_to_the_canary_case() {
        let endpoint = test_local_endpoint().await;
        let system_health = endpoint.drt().system_health();
        assert!(
            system_health.lock().health_check_enabled(),
            "this case is only meaningful with canary verification enabled"
        );
        let instance = dynamo_runtime::component::Instance {
            component: endpoint.component().name().to_string(),
            endpoint: endpoint.name().to_string(),
            namespace: "lifecycle_ns".to_string(),
            instance_id: 1,
            transport: dynamo_runtime::component::TransportType::Tcp("127.0.0.1:0".to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        system_health.lock().register_health_check_target(
            endpoint.name(),
            instance,
            serde_json::json!({}),
        );

        let w = readiness_worker_on(endpoint).await;
        let following = start_following(&w).await;

        // The worker asserting readiness must not override an unverified canary.
        set_worker_health(&w.endpoint, HealthStatus::Ready);
        assert!(
            !system_health.lock().get_health_status().0,
            "a canary-backed endpoint must wait for verification, not the worker"
        );

        // Stand in for a successful canary probe.
        system_health
            .lock()
            .set_endpoint_health_status(w.endpoint.name(), HealthStatus::Ready);
        assert!(system_health.lock().get_health_status().0);

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        settle(&w.worker).await;
        assert!(
            !system_health.lock().get_health_status().0,
            "a withdrawn worker must not keep reporting ready"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        settle(&w.worker).await;
        assert!(
            !system_health.lock().get_health_status().0,
            "the return of readiness must leave readiness to the canary while a target is registered"
        );

        system_health
            .lock()
            .set_endpoint_health_status(w.endpoint.name(), HealthStatus::Ready);
        assert!(
            system_health.lock().get_health_status().0,
            "the canary's verification is what restores readiness"
        );

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A process-local runtime, as the runner gives one to the worker.
    async fn local_drt() -> DistributedRuntime {
        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let config = dynamo_runtime::distributed::DistributedConfig::process_local();
        DistributedRuntime::new(runtime, config).await.unwrap()
    }

    /// The endpoint that a worker with the default settings serves on `drt`.
    fn default_endpoint(drt: &DistributedRuntime) -> dynamo_runtime::component::Endpoint {
        let config = WorkerConfig::default();
        drt.namespace(&config.namespace)
            .unwrap()
            .component(&config.component)
            .unwrap()
            .endpoint(&config.endpoint)
    }

    /// The number of model cards of the endpoint in discovery.
    async fn model_cards(endpoint: &dynamo_runtime::component::Endpoint) -> usize {
        let endpoint_id = endpoint.id();
        endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::EndpointModels {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap()
            .len()
    }

    fn engine_loss() -> DynamoError {
        err(
            ErrorType::Backend(BackendError::EngineShutdown),
            "synthetic engine loss",
        )
    }

    /// A worker that runs on a process-local runtime, with its endpoint in
    /// discovery.
    struct RunningWorker {
        fake: FakePlugin,
        endpoint: dynamo_runtime::component::Endpoint,
        /// The calls token of the connection of the worker.
        calls: CancellationToken,
        /// What the fake sees at the start of `close`.
        closed: Arc<StdMutex<Option<CloseSeen>>>,
        shutdown: CancellationToken,
        run: tokio::task::JoinHandle<Result<(), DynamoError>>,
    }

    async fn running_worker() -> RunningWorker {
        running_worker_with(WorkerConfig::default()).await
    }

    /// [`running_worker`] with worker settings that keep the default endpoint.
    async fn running_worker_with(config: WorkerConfig) -> RunningWorker {
        let fake = FakePlugin::new()
            .with_entries([FakeEntry::tokens()
                .describe(|description| description.model = "lost-mock".to_string())]);
        let worker = fake_worker(&fake, config).await;
        let calls = worker.connection.calls_token();
        let closed = watch_close(&fake, &worker);
        let drt = local_drt().await;
        let endpoint = default_endpoint(&drt);
        let shutdown = CancellationToken::new();
        let run = tokio::spawn(worker.run_with_drt(drt, shutdown.clone()));
        tokio::time::timeout(Duration::from_secs(30), async {
            while serving_instances(&endpoint).await == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker registers its endpoint");
        RunningWorker {
            fake,
            endpoint,
            calls,
            closed,
            shutdown,
            run,
        }
    }

    /// Join the worker, with a time limit above the grace period of the
    /// environment and the close.
    async fn join_worker(
        run: tokio::task::JoinHandle<Result<(), DynamoError>>,
    ) -> Result<(), DynamoError> {
        tokio::time::timeout(Duration::from_secs(30), run)
            .await
            .expect("the worker must stop")
            .unwrap()
    }

    /// Run `test` with a short grace period, so that a test of the order of a
    /// shutdown can see what comes before the grace period and what comes
    /// after it. The variable is process-global, so each test that uses this
    /// is serial.
    async fn with_short_grace<F: std::future::Future>(test: F) -> F::Output {
        temp_env::async_with_vars([(GRACE_PERIOD_ENV, Some("0.4"))], test).await
    }

    /// The grace period of [`with_short_grace`].
    const SHORT_GRACE: Duration = Duration::from_millis(400);

    /// A lost engine withdraws the serving worker, closes the connection, and
    /// makes the worker return the engine's error.
    #[tokio::test]
    #[serial_test::serial]
    async fn lost_engine_withdraws_the_worker_and_returns_its_error() {
        let RunningWorker {
            fake,
            endpoint,
            shutdown,
            run,
            ..
        } = running_worker().await;

        fake.lose(engine_loss());
        let error = join_worker(run)
            .await
            .expect_err("a lost engine fails the worker");
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert!(
            error.to_string().contains("synthetic engine loss"),
            "{error}"
        );
        assert_eq!(
            serving_instances(&endpoint).await,
            0,
            "a lost engine must leave no endpoint"
        );
        assert_eq!(fake.closes(), 1);
        assert!(shutdown.is_cancelled(), "engine loss uses the SIGTERM path");
    }

    /// The loss sequence of a serving worker, in order: withdraw, fire the
    /// calls token, the grace period, `close`, then the error of the loss to
    /// the caller.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_loss_sequence_withdraws_ends_the_calls_waits_and_closes() {
        with_short_grace(async {
            let RunningWorker {
                fake,
                endpoint,
                calls,
                closed,
                run,
                ..
            } = running_worker().await;
            // What discovery and the fake hold when the calls token fires.
            let at_calls_token = tokio::spawn({
                let (fake, endpoint, calls) = (fake.clone(), endpoint.clone(), calls.clone());
                async move {
                    calls.cancelled().await;
                    let fired_at = tokio::time::Instant::now();
                    (fired_at, serving_instances(&endpoint).await, fake.closes())
                }
            });

            fake.lose(engine_loss());
            let error = join_worker(run)
                .await
                .expect_err("a lost engine fails the worker");

            let (fired_at, instances, closes) = join(at_calls_token, "the token watch").await;
            assert_eq!(
                instances, 0,
                "the endpoint must leave discovery before the open calls end"
            );
            assert_eq!(closes, 0, "the open calls must end before `close`");
            let closed = closed.lock().unwrap().expect("`close` must run");
            assert!(closed.calls_token_fired);
            // The watch reads the clock a moment after the token fired.
            assert!(
                closed.at - fired_at >= SHORT_GRACE - Duration::from_millis(100),
                "the grace period must come between the end of the calls and `close`: {:?}",
                closed.at - fired_at
            );
            assert_eq!(fake.order(), ["connect", "close"]);
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::EngineShutdown)
            );
            assert!(
                error.to_string().contains("synthetic engine loss"),
                "{error}"
            );
        })
        .await;
    }

    /// A lost connection ends an open call at once: after the withdraw,
    /// before the grace period ends and before `close`. The call goes through
    /// the local engine that the canary of the operator gives the endpoint:
    /// the call wrapper of the request plane with a JSON surface.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_lost_connection_ends_an_open_call_before_close() {
        use dynamo_runtime::pipeline::Context;
        use futures::StreamExt;

        with_short_grace(async {
            let config = WorkerConfig {
                health_check_payload: Some(serde_json::json!({"token_ids": [1]})),
                ..WorkerConfig::default()
            };
            let RunningWorker {
                fake,
                endpoint,
                run,
                ..
            } = running_worker_with(config).await;
            fake.hold_calls();
            let engine = endpoint
                .drt()
                .local_endpoint_registry()
                .get(endpoint.name())
                .expect("the canary must give the endpoint a local engine");
            let mut stream = engine
                .generate(Context::new(serde_json::json!({"token_ids": [1, 2, 3]})))
                .await
                .expect("the call must start");
            assert!(
                futures::poll!(stream.next()).is_pending(),
                "the engine holds the call open"
            );

            fake.lose(engine_loss());
            let item = tokio::time::timeout(Duration::from_secs(5), stream.next())
                .await
                .expect("the open call must end")
                .expect("the open call must end with an item");
            let error = item.error.expect("the open call must end with an error");
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::EngineShutdown)
            );
            assert_eq!(fake.closes(), 0, "the open call must end before `close`");
            assert_eq!(
                serving_instances(&endpoint).await,
                0,
                "the endpoint must leave discovery before the open calls end"
            );

            join_worker(run)
                .await
                .expect_err("a lost engine fails the worker");
            assert_eq!(fake.closes(), 1);
        })
        .await;
    }

    /// The stop sequence of a serving worker, in order: withdraw, the grace
    /// period, `close` (which fires the calls token), then `Ok`.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_stop_sequence_withdraws_waits_and_closes() {
        with_short_grace(async {
            let RunningWorker {
                fake,
                endpoint,
                calls,
                closed,
                shutdown,
                run,
            } = running_worker().await;

            let stopped_at = tokio::time::Instant::now();
            shutdown.cancel();
            wait_for_serving_instances(&endpoint, 0).await;
            assert!(
                !calls.is_cancelled(),
                "an open call must run on through the grace period"
            );
            assert_eq!(fake.closes(), 0, "`close` must come after the grace period");

            join_worker(run).await.expect("a stop is not a failure");

            let closed = closed.lock().unwrap().expect("`close` must run");
            assert!(
                closed.calls_token_fired,
                "the calls token must fire before `close` of the plugin"
            );
            assert!(
                closed.at - stopped_at >= SHORT_GRACE,
                "`close` must come after the grace period: {:?}",
                closed.at - stopped_at
            );
            assert_eq!(fake.order(), ["connect", "close"]);
        })
        .await;
    }

    /// How a stop and a loss meet.
    #[derive(Clone, Copy, Debug)]
    enum Meet {
        /// The connection is lost in the grace period of a stop.
        LossInTheStop,
        /// A stop comes in the grace period of a loss.
        StopInTheLoss,
        /// The two come before the worker reads one of them.
        Together,
    }

    /// `close` runs one time when a stop and a loss meet. A stop that came
    /// first stays a stop; a loss that came first gives its error.
    #[tokio::test]
    #[serial_test::serial]
    async fn close_runs_one_time_when_a_stop_and_a_loss_meet() {
        with_short_grace(async {
            for meet in [Meet::LossInTheStop, Meet::StopInTheLoss, Meet::Together] {
                let RunningWorker {
                    fake,
                    endpoint,
                    shutdown,
                    run,
                    ..
                } = running_worker().await;

                match meet {
                    Meet::LossInTheStop => {
                        shutdown.cancel();
                        wait_for_serving_instances(&endpoint, 0).await;
                        fake.lose(engine_loss());
                    }
                    Meet::StopInTheLoss => {
                        fake.lose(engine_loss());
                        wait_for_serving_instances(&endpoint, 0).await;
                        shutdown.cancel();
                    }
                    Meet::Together => {
                        fake.lose(engine_loss());
                        shutdown.cancel();
                    }
                }
                let result = join_worker(run).await;

                match meet {
                    Meet::LossInTheStop | Meet::Together => {
                        result.unwrap_or_else(|error| panic!("{meet:?}: a stop failed: {error}"))
                    }
                    Meet::StopInTheLoss => {
                        let error = result.expect_err("a loss that came first fails the worker");
                        assert!(
                            error.to_string().contains("synthetic engine loss"),
                            "{error}"
                        );
                    }
                }
                assert_eq!(fake.closes(), 1, "{meet:?}");
                assert_eq!(fake.order(), ["connect", "close"], "{meet:?}");
                assert_eq!(serving_instances(&endpoint).await, 0, "{meet:?}");
            }
        })
        .await;
    }

    /// A stop that comes before the worker serves publishes nothing, and the
    /// worker still closes the connection that it holds, one time.
    #[tokio::test]
    async fn a_shutdown_before_the_worker_serves_closes_the_connection_one_time() {
        let fake = FakePlugin::new();
        let worker = fake_worker(&fake, WorkerConfig::default()).await;
        let drt = local_drt().await;
        let endpoint = default_endpoint(&drt);
        let shutdown = CancellationToken::new();
        shutdown.cancel();

        tokio::time::timeout(Duration::from_secs(5), worker.run_with_drt(drt, shutdown))
            .await
            .expect("the worker must stop")
            .expect("a stop before the worker serves is not a failure");

        assert_eq!(fake.closes(), 1);
        assert_eq!(serving_instances(&endpoint).await, 0);
        assert_eq!(model_cards(&endpoint).await, 0);
    }

    /// A setting that the worker cannot serve fails before anything is
    /// published, and the worker still closes the connection, one time.
    #[tokio::test]
    async fn a_worker_that_cannot_serve_its_settings_publishes_nothing_and_closes_one_time() {
        let fake = FakePlugin::new();
        let config = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Decode,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let worker = fake_worker(&fake, config).await;
        let drt = local_drt().await;
        let endpoint = default_endpoint(&drt);

        let error = tokio::time::timeout(
            Duration::from_secs(5),
            worker.run_with_drt(drt, CancellationToken::new()),
        )
        .await
        .expect("the worker must stop")
        .expect_err("the worker must refuse the setting");

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(fake.closes(), 1);
        assert_eq!(serving_instances(&endpoint).await, 0);
        assert_eq!(model_cards(&endpoint).await, 0);
    }

    /// An entry that is not ready when the worker starts gets its model card
    /// and no placement before the first `true`, and the worker does not say
    /// that it is ready until then.
    #[tokio::test]
    #[serial_test::serial]
    async fn an_entry_that_is_not_ready_at_the_start_gets_its_card_and_no_placement() {
        with_each_health_route_shape(|| {
            temp_env::async_with_vars(
                [(GRACE_PERIOD_ENV, Some("0"))],
                not_ready_at_the_start_case(),
            )
        })
        .await;
    }

    async fn not_ready_at_the_start_case() {
        let endpoint = test_local_endpoint().await;
        let system_health = endpoint.drt().system_health();
        let (ready, readiness) = tokio::sync::watch::channel(false);
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens().with_readiness(readiness)]);
        let mut worker = fake_worker(&fake, WorkerConfig::default()).await;
        // Records each discovery call of the hold.
        let gate = install_gate(&worker, Vec::new()).await;
        let mutation = worker.engine_route_mutation.clone();
        let shutdown = CancellationToken::new();
        let serve = tokio::spawn({
            let (endpoint, shutdown) = (endpoint.clone(), shutdown.clone());
            async move { worker.serve_with_orchestrator(endpoint, shutdown).await }
        });

        // The runtime registers the endpoint when it starts it; the first pass
        // of the hold withdraws it before the worker says that it is ready.
        tokio::time::timeout(Duration::from_secs(30), async {
            while gate.attempts() != [false] {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the first pass must withdraw the endpoint");
        // Wait behind the first pass for the discovery lock.
        drop(mutation.lock().await);
        assert_eq!(
            serving_instances(&endpoint).await,
            0,
            "an entry that is not ready must have no placement"
        );
        assert_eq!(model_cards(&endpoint).await, 1, "the model card must stay");
        assert!(
            !system_health.lock().get_health_status().0,
            "a worker with no placement must not report ready"
        );

        ready.send_replace(true);
        wait_for_serving_instances(&endpoint, 1).await;
        assert!(
            health_reaches(&system_health, true).await,
            "the first true must make the worker ready"
        );
        assert_eq!(gate.attempts(), [false, true]);

        shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(120), serve)
            .await
            .expect("serve loop must finish after shutdown")
            .unwrap()
            .expect("a stop is not a failure");
        assert_eq!(fake.closes(), 1);
    }

    /// A stop that arrives while the first pass of the hold waits for
    /// discovery ends that pass: the worker does not wait for a discovery
    /// call that does not return, it never says that it is ready, and it
    /// closes the connection one time.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_stop_ends_the_first_pass_of_the_hold() {
        temp_env::async_with_vars([(GRACE_PERIOD_ENV, Some("0"))], async {
            let endpoint = test_local_endpoint().await;
            let system_health = endpoint.drt().system_health();
            let (_ready, readiness) = tokio::sync::watch::channel(false);
            let fake =
                FakePlugin::new().with_entries([FakeEntry::tokens().with_readiness(readiness)]);
            let mut worker = fake_worker(&fake, WorkerConfig::default()).await;
            // The withdraw of the first pass reaches the gate and does not return.
            let (step, entered, _release) = hold();
            let gate = install_gate(&worker, vec![step]).await;
            let shutdown = CancellationToken::new();
            let serve = tokio::spawn({
                let (endpoint, shutdown) = (endpoint.clone(), shutdown.clone());
                async move { worker.serve_with_orchestrator(endpoint, shutdown).await }
            });
            wait_entered(&entered).await;
            assert!(!serve.is_finished());

            shutdown.cancel();
            join(serve, "the worker")
                .await
                .expect("a stop is not a failure");

            assert_eq!(gate.attempts(), [false], "the hold made no other call");
            assert_eq!(serving_instances(&endpoint).await, 0);
            assert!(
                !system_health.lock().get_health_status().0,
                "a worker that stops in its first pass must not report ready"
            );
            assert_eq!(fake.closes(), 1);
        })
        .await;
    }

    /// The sender of the readiness of an entry can go away while the worker
    /// serves: the last value stays in force, and the worker serves on.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_dropped_readiness_sender_leaves_the_serving_worker_as_it_is() {
        temp_env::async_with_vars([(GRACE_PERIOD_ENV, Some("0"))], async {
            for last_value in [true, false] {
                let endpoint = test_local_endpoint().await;
                let system_health = endpoint.drt().system_health();
                let (ready, readiness) = tokio::sync::watch::channel(true);
                let fake =
                    FakePlugin::new().with_entries([FakeEntry::tokens().with_readiness(readiness)]);
                let mut worker = fake_worker(&fake, WorkerConfig::default()).await;
                let mutation = worker.engine_route_mutation.clone();
                let shutdown = CancellationToken::new();
                let serve = tokio::spawn({
                    let (endpoint, shutdown) = (endpoint.clone(), shutdown.clone());
                    async move { worker.serve_with_orchestrator(endpoint, shutdown).await }
                });
                wait_for_serving_instances(&endpoint, 1).await;
                assert!(health_reaches(&system_health, true).await);
                let placed = usize::from(last_value);
                if !last_value {
                    ready.send_replace(false);
                    wait_for_serving_instances(&endpoint, 0).await;
                    assert!(health_reaches(&system_health, false).await);
                }

                drop(ready);
                // Let the follower see that the sender is gone, then wait
                // behind it for the discovery lock.
                yield_to_others().await;
                drop(mutation.lock().await);

                assert_eq!(serving_instances(&endpoint).await, placed, "{last_value}");
                assert_eq!(
                    system_health.lock().get_health_status().0,
                    last_value,
                    "the health of the worker must stay as the last value left it"
                );
                assert!(!serve.is_finished(), "the worker must serve on");
                assert_eq!(fake.closes(), 0);

                shutdown.cancel();
                tokio::time::timeout(Duration::from_secs(120), serve)
                    .await
                    .expect("serve loop must finish after shutdown")
                    .unwrap()
                    .expect("a stop is not a failure");
                assert_eq!(fake.closes(), 1);
            }
        })
        .await;
    }

    /// Ensures a payload-free Rust backend publishes readiness while it is
    /// serviceable and withdraws it again on shutdown.
    #[tokio::test]
    #[serial_test::serial]
    async fn shutdown_returns_the_serving_worker_to_not_ready() {
        with_each_health_route_shape(shutdown_returns_the_serving_worker_to_not_ready_case).await;
    }

    async fn shutdown_returns_the_serving_worker_to_not_ready_case() {
        let (endpoint, system_health, mut worker) = payload_free_serving_worker().await;

        let shutdown = CancellationToken::new();
        let serve = tokio::spawn({
            let shutdown = shutdown.clone();
            async move { worker.serve_with_orchestrator(endpoint, shutdown).await }
        });

        let became_ready = health_reaches(&system_health, true).await;
        shutdown.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(120), serve)
            .await
            .expect("serve loop must finish after shutdown");
        assert!(
            became_ready,
            "shutdown case needs a ready worker to start from; serve loop returned {outcome:?}"
        );
        assert!(
            !system_health.lock().get_health_status().0,
            "worker must report not ready again after the shutdown path runs"
        );
    }

    /// An orchestrator probes the runtime's `/health` route over HTTP, not
    /// `SystemHealth::get_health_status`. This drives the same serve path with
    /// the system status server running and asserts the served route moves from
    /// `503 notready` to `200 ready` and back, so the wiring between this
    /// crate's readiness writes and the route a probe reads is covered too.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_health_route_follows_the_serving_worker() {
        use dynamo_runtime::config::environment_names::runtime::system::{
            DYN_SYSTEM_HOST, DYN_SYSTEM_PORT,
        };

        with_each_health_route_shape(|| {
            // Port 0 takes whatever port is free, and loopback keeps the
            // server off the host's other interfaces.
            temp_env::async_with_vars(
                [
                    (DYN_SYSTEM_HOST, Some("127.0.0.1")),
                    (DYN_SYSTEM_PORT, Some("0")),
                ],
                the_health_route_follows_the_serving_worker_case(),
            )
        })
        .await;
    }

    async fn the_health_route_follows_the_serving_worker_case() {
        let (endpoint, _system_health, mut worker) = payload_free_serving_worker().await;
        let health_url = {
            let server = endpoint
                .drt()
                .system_status_server_info()
                .expect("DYN_SYSTEM_PORT=0 must start the system status server");
            format!("http://{}/health", server.socket_addr)
        };
        let client = reqwest::Client::new();

        assert_eq!(
            probe_health_route(&client, &health_url).await,
            (503, "notready".to_string()),
            "a worker that has not begun serving must fail the readiness probe"
        );

        let shutdown = CancellationToken::new();
        let serve = tokio::spawn({
            let shutdown = shutdown.clone();
            async move { worker.serve_with_orchestrator(endpoint, shutdown).await }
        });

        let served_ready = health_route_reaches(&client, &health_url, 200).await;
        shutdown.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(120), serve)
            .await
            .expect("serve loop must finish after shutdown");
        assert!(
            served_ready,
            "health route must pass the probe while the worker is serving; serve loop returned {outcome:?}"
        );
        assert_eq!(
            probe_health_route(&client, &health_url).await,
            (503, "notready".to_string()),
            "health route must fail the probe again after the shutdown path runs"
        );
    }

    #[cfg(feature = "integration")]
    #[tokio::test]
    async fn model_taint_update_route_updates_registered_base_model() {
        let endpoint = test_endpoint().await;
        let endpoint_id = endpoint.id();
        endpoint
            .drt()
            .discovery()
            .register(DiscoverySpec::Model {
                namespace: endpoint_id.namespace.clone(),
                component: endpoint_id.component.clone(),
                endpoint: endpoint_id.name.clone(),
                card_json: serde_json::json!({
                    "display_name": "mock",
                    "runtime_config": {
                        "taints": ["old", "dynamo.topology/zone=west"],
                        "topology_domains": {"zone": "west"},
                    },
                }),
                model_suffix: None,
            })
            .await
            .unwrap();

        let worker = fake_worker(&FakePlugin::new(), WorkerConfig::default()).await;
        worker.register_model_taint_update_route(&endpoint);
        worker.activate_engine_routes().await;
        let callback = endpoint
            .drt()
            .engine_routes()
            .get(MODEL_TAINT_UPDATE_ROUTE)
            .unwrap();

        let response = callback(serde_json::json!({
            "taints": ["capacity/fast", "capacity/fast"]
        }))
        .await
        .unwrap();
        assert_eq!(
            response,
            serde_json::json!({"status": "ok", "taints": ["capacity/fast"]})
        );

        let models = endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::EndpointModels {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap();
        let [DiscoveryInstance::Model { card_json, .. }] = models.as_slice() else {
            panic!("expected one registered model");
        };
        let taints = card_json["runtime_config"]["taints"].as_array().unwrap();
        assert!(taints.contains(&serde_json::json!("capacity/fast")));
        assert!(taints.contains(&serde_json::json!("dynamo.topology/zone=west")));
        assert!(!taints.contains(&serde_json::json!("old")));
    }
}
