// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One connection to SGLang's native `sglang.api.v1` gRPC server or to its
//! native HTTP encoder: what the SGLang plugin returns from `connect`.

use std::collections::HashMap;
use std::net::IpAddr;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_backend_common::connection::{
    CallContext, Description, EngineConnection, Entry, EntryList, EntryServing, ItemStream,
    KvEventSource, ReleaseRule, ReplyStream, Serving, Shapes, TokenDescription, TokenHead,
    TokenInput, Tokens,
};
use dynamo_backend_common::structural_tag::{StructuralTagFlag, resolve_structural_tag};
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
use dynamo_backend_common::{
    DisaggregationMode, DynamoError, LLMEngineOutput, LLMEngineOutputExt, ModelInput,
    PreprocessedRequest, WorkerConfig, usage,
};
use dynamo_model_card::local_model::runtime_config::{
    TOKEN_BUDGET_RUNTIME_KEY, TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY, TokenBudget,
};
use serde_json::Value;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::client::{self, AbortRpc, Client, GRPC_SERVICE, Pool, Retry, WORKER_GROUP_KEY};
use crate::discovery::{self, EngineInfo, sglang_eagle_enabled};
use crate::encoder::{self, Encoder};
use crate::listeners::{Listener, NodeListeners};
use crate::native_http::{self, NativeHttp};
use crate::node::{self, NodeInfo, NodeTable};
use crate::proto as pb;
use crate::protocol::{FrameOutput, ResponseConverter, Target, build_generate_request};

/// One connection to SGLang, with one tokens entry.
///
/// The serving object of the entry holds the gRPC channels and the native HTTP
/// clients of the node's listeners, or the encoder's HTTP client. The host
/// keeps that object for as long as it has the entry, so the connection
/// releases through `stop`: `close` and `Drop` cancel it, which ends the watch
/// task and each open call.
pub(crate) struct SglangConnection {
    entries: EntryList,
    stop: CancellationToken,
    /// Cancelled once SGLang is lost, with the reason set first.
    lost: CancellationToken,
    lost_reason: Arc<std::sync::OnceLock<String>>,
    is_closed: AtomicBool,
}

/// What a call reaches behind the entry.
enum Service {
    Language(Arc<Language>),
    Encoder(Arc<Encoder>),
}

/// The listeners of a language node and what each call needs of the node.
struct Language {
    mode: DisaggregationMode,
    bootstrap_host: Option<String>,
    /// Media requests must carry an encoder result, which SGLang then consumes.
    route_to_encoder: bool,
    listeners: NodeListeners,
    combined_token_limit: Option<u32>,
    /// The time limit of one Abort RPC.
    abort_timeout: Duration,
}

/// The serving object of the entry.
struct SglangServing {
    service: Service,
    /// The stop token of the connection.
    stop: CancellationToken,
}

/// What SGLang reports at the endpoint a `connect` dials.
enum NativeService {
    /// The node's listeners, as the endpoint's listener reported them.
    Language(NodeTable),
    Encoder(Arc<Encoder>),
}

/// The role and the identity that a `connect` found before it reaches the
/// node's other listeners, and the worker settings of its entry.
struct Bootstrap {
    endpoint: GrpcEndpoint,
    transport: GrpcTransportConfig,
    disaggregation_mode: DisaggregationMode,
    bootstrap_host: Option<String>,
    service: NativeService,
    route_to_encoder: bool,
    native_http_max_event_bytes: usize,
    /// The caller's worker settings, with what SGLang reports filled in.
    worker: WorkerConfig,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DiscoveredKvEventSource {
    endpoint: String,
    topic: String,
    dp_rank: u32,
}

/// Default for [`SglangEngineOptions::native_http_max_event_bytes`].
pub const DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES: NonZeroUsize =
    NonZeroUsize::new(512 * 1024 * 1024).unwrap();

/// The bootstrap host of a prefill engine when neither
/// [`SglangEngineOptions::bootstrap_host`] nor SGLang names a routable one.
/// The plugin chooses it from the host of the target, in each `connect`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BootstrapHostFallback {
    /// This process's routable address, then the endpoint's host when it is
    /// routable. For a process that runs beside SGLang, as the sidecar does.
    LocalAddress,
    /// The host `endpoint` dials, as it is given. For a process on another
    /// host, whose own address is not SGLang's. The caller dials SGLang at an
    /// address its decode engines can reach: a loopback or Unix-socket
    /// endpoint advertises loopback, which reaches SGLang only from its own
    /// host.
    EndpointHost,
}

/// What an encode worker serves. SGLang's native HTTP encoder reports no
/// metadata, so the caller names its model. Set only when
/// [`SglangEngineOptions::worker`] has the encode role.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SglangEncoderOptions {
    /// The model the encoder loaded. Required for an encode worker.
    pub model_path: Option<String>,
    /// The tokenizer the language workers register with, when it is not
    /// `model_path`.
    pub tokenizer_path: Option<String>,
    /// The model name the language workers serve under.
    pub served_model_name: Option<String>,
    /// The encoder URL its language workers dial, when they cannot reach
    /// [`SglangEngineOptions::endpoint`] as it is given.
    pub advertise_endpoint: Option<String>,
}

impl SglangEncoderOptions {
    fn is_set(&self) -> bool {
        self.model_path.is_some()
            || self.tokenizer_path.is_some()
            || self.served_model_name.is_some()
            || self.advertise_endpoint.is_some()
    }
}

/// What a `connect` of the SGLang plugin needs beyond what SGLang reports
/// about itself.
#[derive(Clone, Debug)]
pub struct SglangEngineOptions {
    /// A listener of the SGLang node this engine serves. For an encode
    /// worker, the native encoder's HTTP listener.
    pub endpoint: GrpcEndpoint,
    pub transport: GrpcTransportConfig,
    /// Reachable host that decode engines use to connect to a prefill engine's
    /// disaggregation bootstrap port. By default it is derived from SGLang's
    /// concrete `host`, then `dist_init_addr`, then a fallback that follows
    /// the host of the target: the address of this process in a sidecar, and
    /// the host that `endpoint` dials in a frontend.
    pub bootstrap_host: Option<String>,
    /// Maximum size, in bytes, of one event line in SGLang's native
    /// `/generate` stream. Each in-flight request may buffer up to this much.
    pub native_http_max_event_bytes: NonZeroUsize,
    /// An explicit structural-tag setting. When unset, structural tags are on.
    pub structural_tag: Option<StructuralTagFlag>,
    /// The model of an encode worker. Left at its default for a language
    /// worker.
    pub encoder: SglangEncoderOptions,
    /// The caller's worker settings. The entry's description has them with
    /// `disaggregation_mode`, `model_name` and `served_model_name` replaced by
    /// what SGLang reports, `model_input` set to `Tokens`, and a
    /// disaggregated role's `component` replaced by that role's. A parser the
    /// caller set is kept; one left unset is SGLang's. `structural_tag` comes
    /// from the option above, not from this field.
    ///
    /// The encode role is the caller's to set, since the native encoder
    /// reports none: `disaggregation_mode` then stays `Encode`, and the model
    /// comes from `encoder`. `route_to_encoder` is kept on an aggregated
    /// language worker, which then takes media only as an encoder result.
    pub worker: WorkerConfig,
}

impl SglangEngineOptions {
    /// Options for the SGLang listener at `endpoint`, with default transport
    /// and worker settings.
    pub fn new(endpoint: GrpcEndpoint) -> Self {
        Self {
            endpoint,
            transport: GrpcTransportConfig::default(),
            bootstrap_host: None,
            native_http_max_event_bytes: DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES,
            structural_tag: None,
            encoder: SglangEncoderOptions::default(),
            worker: WorkerConfig::default(),
        }
    }

    /// Reject settings this engine cannot serve, before contacting SGLang.
    pub fn validate(&self) -> Result<(), DynamoError> {
        self.transport.validate()?;
        if !self.worker.disaggregation_mode.is_encode() {
            if self.encoder.is_set() {
                return Err(client::invalid_argument(
                    "the --encoder-* options require --disaggregation-mode encode",
                ));
            }
            return Ok(());
        }
        if self.worker.route_to_encoder {
            return Err(client::invalid_argument(
                "--route-to-encoder is not meaningful on an encode worker",
            ));
        }
        self.encoder_model_path().map(|_| ())
    }

    /// The model an encode worker serves, which the native encoder does not
    /// report.
    fn encoder_model_path(&self) -> Result<&str, DynamoError> {
        self.encoder
            .model_path
            .as_deref()
            .filter(|path| !path.trim().is_empty())
            .ok_or_else(|| {
                client::invalid_argument(
                    "--disaggregation-mode encode requires --encoder-model-path",
                )
            })
    }
}

/// Ask SGLang what it serves, wait until every listener of its node is
/// healthy, and give the connection that serves it.
///
/// The whole call has one time budget: `transport.startup_deadline`, or
/// `connect_timeout` when that is shorter. Each wait uses what is left of it.
/// Nothing that the call starts outlives its future: the watch task starts
/// after the last wait.
///
/// `bootstrap_host_fallback` is the last fallback of the bootstrap host of a
/// prefill engine. The plugin chooses it from the host of the target.
pub(crate) async fn connect(
    options: SglangEngineOptions,
    bootstrap_host_fallback: BootstrapHostFallback,
    connect_timeout: Duration,
) -> Result<SglangConnection, DynamoError> {
    options.validate()?;
    let budget = options.transport.startup_deadline.min(connect_timeout);
    let deadline = client::startup_deadline(budget)?;
    // The channel pool and the error texts read the deadline of the transport.
    let options = SglangEngineOptions {
        transport: GrpcTransportConfig {
            startup_deadline: budget,
            ..options.transport
        },
        ..options
    };
    end_at(
        deadline,
        budget,
        connect_by(options, bootstrap_host_fallback, deadline),
    )
    .await
}

/// Give what `connecting` gives, or a connection-timeout error at `deadline`.
/// Each wait of a `connect` ends at `deadline` with an error of its own. This
/// limit is for a wait that does not.
async fn end_at<T>(
    deadline: Instant,
    budget: Duration,
    connecting: impl Future<Output = Result<T, DynamoError>>,
) -> Result<T, DynamoError> {
    match tokio::time::timeout_at(deadline, connecting).await {
        Ok(connected) => connected,
        Err(_) => Err(client::connection_timeout(format!(
            "SGLang connect did not end within {budget:?}"
        ))),
    }
}

async fn connect_by(
    options: SglangEngineOptions,
    bootstrap_host_fallback: BootstrapHostFallback,
    deadline: Instant,
) -> Result<SglangConnection, DynamoError> {
    // The native encoder serves HTTP only, so it has no discovery RPCs.
    let bootstrap = if options.worker.disaggregation_mode.is_encode() {
        Bootstrap::from_encoder_options(options)?
    } else {
        let discovery =
            client::bootstrap_discover(&options.endpoint, &options.transport, deadline).await?;
        Bootstrap::from_discovered(options, bootstrap_host_fallback, discovery)?
    };
    bootstrap.connect(deadline).await
}

impl Bootstrap {
    /// An encode worker for SGLang's native HTTP encoder at `endpoint`. The
    /// encoder reports no metadata, so the model comes from the options.
    fn from_encoder_options(options: SglangEngineOptions) -> Result<Self, DynamoError> {
        let model_path = options.encoder_model_path()?.to_string();
        let SglangEngineOptions {
            endpoint,
            transport,
            native_http_max_event_bytes,
            structural_tag,
            encoder,
            worker,
            ..
        } = options;
        let nonblank = |value: Option<String>| value.filter(|value| !value.trim().is_empty());
        let tokenizer = nonblank(encoder.tokenizer_path).unwrap_or_else(|| model_path.clone());
        let served_model_name = nonblank(encoder.served_model_name);
        let service = Encoder::new(
            &endpoint,
            encoder.advertise_endpoint.as_deref(),
            model_path,
            served_model_name.clone(),
            transport.connect_attempt_timeout,
        )?;
        // A loopback address here reaches only language workers on this host.
        tracing::info!(
            %endpoint,
            advertised = service.advertised(),
            model = %tokenizer,
            "sglang sidecar configured for a native HTTP encoder"
        );

        let disaggregation_mode = DisaggregationMode::Encode;
        let worker = WorkerConfig {
            component: disaggregation_mode
                .registration_component(&worker.component)
                .to_string(),
            disaggregation_mode,
            model_name: tokenizer,
            served_model_name,
            model_input: ModelInput::Tokens,
            structural_tag: resolve_structural_tag(structural_tag.as_ref(), true),
            route_to_encoder: false,
            ..worker
        };

        Ok(Self {
            endpoint,
            transport,
            disaggregation_mode,
            bootstrap_host: None,
            service: NativeService::Encoder(Arc::new(service)),
            route_to_encoder: false,
            native_http_max_event_bytes: native_http_max_event_bytes.get(),
            worker,
        })
    }

    /// A language worker, whose role and identity SGLang reports.
    fn from_discovered(
        options: SglangEngineOptions,
        bootstrap_host_fallback: BootstrapHostFallback,
        discovery: EngineInfo,
    ) -> Result<Self, DynamoError> {
        let SglangEngineOptions {
            endpoint,
            transport,
            bootstrap_host,
            native_http_max_event_bytes,
            structural_tag,
            encoder: _,
            worker,
        } = options;
        let disaggregation_mode = discovery.disaggregation_mode;
        let route_to_encoder = worker.route_to_encoder;
        if route_to_encoder && disaggregation_mode != DisaggregationMode::Aggregated {
            return Err(client::invalid_argument(
                "--route-to-encoder requires an aggregated SGLang worker; split prefill/decode \
                 with an external encoder is not supported",
            ));
        }
        let bootstrap_host = if disaggregation_mode.is_prefill() {
            resolve_bootstrap_host(
                bootstrap_host.as_deref(),
                bootstrap_host_fallback,
                &endpoint,
                &discovery,
            )?
        } else {
            None
        };
        if disaggregation_mode.is_prefill() {
            discovery_bootstrap_port(&discovery)?;
        }
        tracing::info!(
            %endpoint,
            mode = ?disaggregation_mode,
            model = %discovery.model_path,
            listeners = discovery.table.len(),
            "sglang sidecar bootstrapped native gRPC discovery"
        );

        let worker = WorkerConfig {
            component: disaggregation_mode
                .registration_component(&worker.component)
                .to_string(),
            disaggregation_mode,
            // The identity of the engine is what SGLang reports, also when the
            // caller set a name: the entry registers the model that the engine
            // serves, under the name that the engine serves it by.
            model_name: discovery.tokenizer_path.clone(),
            served_model_name: discovery.served_model_name.clone(),
            model_input: ModelInput::Tokens,
            reasoning_parser: worker
                .reasoning_parser
                .or_else(|| discovery.reasoning_parser.clone()),
            tool_call_parser: worker
                .tool_call_parser
                .or_else(|| discovery.tool_call_parser.clone()),
            structural_tag: resolve_structural_tag(structural_tag.as_ref(), true),
            route_to_encoder,
            ..worker
        };

        Ok(Self {
            endpoint,
            transport,
            disaggregation_mode,
            bootstrap_host,
            service: NativeService::Language(discovery.table),
            route_to_encoder,
            native_http_max_event_bytes: native_http_max_event_bytes.get(),
            worker,
        })
    }

    /// Reach what the bootstrap found and build the connection that serves
    /// it. Every wait ends at `deadline`.
    async fn connect(&self, deadline: Instant) -> Result<SglangConnection, DynamoError> {
        match &self.service {
            NativeService::Encoder(encoder) => {
                encoder
                    .await_health(deadline, self.transport.retry_interval)
                    .await?;
                let mut description = encoder.description(self.worker.clone());
                description.shapes = Shapes::ONE_IN_MANY_OUT;
                description.release = ReleaseRule::EncoderResult;
                Ok(SglangConnection::serve(
                    description,
                    Vec::new(),
                    Service::Encoder(Arc::clone(encoder)),
                    encoder.watch_serving(),
                ))
            }
            NativeService::Language(table) => self.connect_language(table, deadline).await,
        }
    }

    /// Connect to every listener of the node, wait until each is healthy, and
    /// describe the node as one entry.
    async fn connect_language(
        &self,
        table: &NodeTable,
        deadline: Instant,
    ) -> Result<SglangConnection, DynamoError> {
        let mode = self.disaggregation_mode;
        // Every listener, concurrently, under the one deadline: a node
        // registers only when all of its ranks can serve.
        let endpoints = (0..table.len())
            .map(|index| node::listener_endpoint(&self.endpoint, table, index))
            .collect::<Result<Vec<_>, _>>()?;
        let started = futures::future::try_join_all(table.listeners.iter().zip(&endpoints).map(
            |(entry, endpoint)| self.start_listener(endpoint, entry.dp_rank, table, deadline),
        ))
        .await?;
        let infos: Vec<_> = started.iter().map(|(_, info)| info).collect();
        let node = NodeInfo::from_listeners(table, &infos, mode)?;

        let mut description = build_description(
            &node,
            mode,
            self.bootstrap_host.clone(),
            node.bootstrap_ports[0],
            self.worker.clone(),
        )?;
        // Before native HTTP readiness, which may spend the rest of the
        // deadline: the worker group's DNS lookup needs some of it.
        let kv_event_sources = discover_kv_event_sources(&node, &mut description, deadline).await?;
        let native_http = self.native_http(&started, &endpoints, deadline).await?;
        if self.route_to_encoder {
            encoder::require_encoder_result(&mut description);
        }
        if native_http.is_some() {
            description
                .runtime_data
                .insert("sglang_generate".into(), true.into());
            description.runtime_data.insert(
                dynamo_model_card::local_model::runtime_config::GENERATE_ENGINE_INFO_RUNTIME_KEY
                    .into(),
                generate_engine_info(&node.engine),
            );
        }
        let mut native_http = native_http.map(Vec::into_iter);
        let listeners = started
            .into_iter()
            .zip(endpoints)
            .zip(&node.bootstrap_ports)
            .map(|(((pool, info), endpoint), bootstrap_port)| {
                let native_http = native_http.as_mut().and_then(Iterator::next);
                Listener {
                    dp_rank: info.dp_rank,
                    endpoint,
                    pool,
                    native_http,
                    bootstrap_port: *bootstrap_port,
                }
            })
            .collect::<Vec<_>>();
        let connection_count: usize = listeners.iter().map(|listener| listener.pool.len()).sum();
        let listeners = NodeListeners::new(node.start_rank, node.global_dp_size, listeners)?;
        let serving = listeners.watch_serving(self.transport.connect_attempt_timeout);

        let kv_event_source_count = kv_event_sources.len();
        let combined_token_limit = combined_token_limit(&node.engine);
        if lacks_draft_reserve(&node.engine) {
            tracing::warn!(
                "SGLang runs EAGLE speculative decoding but reports no draft-token reserve \
                 (GetServerInfo.num_reserved_tokens); it predates the api.v1 discovery fields \
                 listed in lib/sidecar/sglang/README.md, so no token budget is published"
            );
        }
        if combined_token_limit.is_none() {
            tracing::warn!("requests without max_tokens keep SGLang's 128-token default");
        }
        tracing::info!(
            model = %description.model,
            mode = ?mode,
            dp_ranks = ?(node.start_rank..node.start_rank + node.size),
            dp_size = node.global_dp_size,
            listeners = ?table.listeners,
            bootstrap_ports = ?node.bootstrap_ports,
            connections = connection_count,
            kv_event_sources = kv_event_source_count,
            "sglang sidecar started"
        );
        // The host subscribes to these only when KV routing is on.
        let kv_events = kv_event_sources
            .into_iter()
            .map(|source| KvEventSource::Zmq {
                heartbeat_timeout: None,
                endpoint: source.endpoint,
                topic: source.topic,
                dp_rank: source.dp_rank,
                image_token_id: None,
                idempotent_stores: true,
            })
            .collect();
        let language = Language {
            mode,
            bootstrap_host: self.bootstrap_host.clone(),
            route_to_encoder: self.route_to_encoder,
            listeners,
            combined_token_limit,
            abort_timeout: self.transport.connect_attempt_timeout,
        };
        Ok(SglangConnection::serve(
            description,
            kv_events,
            Service::Language(Arc::new(language)),
            serving,
        ))
    }

    /// Connect to the listener for `dp_rank` and wait until it is healthy,
    /// then discover it. Errors name the listener.
    async fn start_listener(
        &self,
        endpoint: &GrpcEndpoint,
        dp_rank: u32,
        table: &NodeTable,
        deadline: Instant,
    ) -> Result<(Pool, EngineInfo), DynamoError> {
        async {
            let pool = Pool::connect(endpoint, &self.transport, deadline).await?;
            let mut control = pool.control_client();
            self.await_ready(&control, deadline, dp_rank, endpoint)
                .await?;
            let info = discovery::engine_info(client::discover(&mut control, deadline).await?)?;
            if info.disaggregation_mode != self.disaggregation_mode {
                return Err(client::invalid_argument(format!(
                    "SGLang role changed since bootstrap: registered as {:?}, now reports {:?}",
                    self.disaggregation_mode, info.disaggregation_mode
                )));
            }
            if info.dp_rank != dp_rank || info.table.listeners != table.listeners {
                return Err(client::invalid_argument(
                    "SGLang's node listener table changed since bootstrap",
                ));
            }
            Ok((pool, info))
        }
        .await
        .map_err(|error: DynamoError| {
            DynamoError::builder()
                .error_type(error.error_type())
                .message(format!(
                    "SGLang listener for DP rank {dp_rank} at {endpoint}: {}",
                    error.message()
                ))
                .build()
        })
    }

    async fn await_ready(
        &self,
        client: &Client,
        deadline: Instant,
        dp_rank: u32,
        endpoint: &GrpcEndpoint,
    ) -> Result<(), DynamoError> {
        client::retry_until(
            self.transport.retry_interval,
            deadline,
            &format!("SGLang listener for DP rank {dp_rank} at {endpoint} is not healthy yet"),
            || {
                let mut client = client.clone();
                async move {
                    match client::health_check(&mut client, deadline).await {
                        Ok(true) => Retry::Stop(Ok(())),
                        Ok(false) => Retry::Again("SGLang reported unhealthy".to_string()),
                        Err(error) => Retry::Again(format!("HealthCheck RPC failed: {error}")),
                    }
                }
            },
            |reason| {
                client::engine_shutdown(format!(
                    "SGLang did not become healthy within {:?}: {reason}",
                    self.transport.startup_deadline
                ))
            },
        )
        .await
    }

    /// Each listener's native HTTP, when every listener's is ready; native
    /// `/generate` then reaches the request's own listener. Otherwise the
    /// sidecar serves gRPC only and warns.
    async fn native_http(
        &self,
        started: &[(Pool, EngineInfo)],
        endpoints: &[GrpcEndpoint],
        deadline: Instant,
    ) -> Result<Option<Vec<NativeHttp>>, DynamoError> {
        let mut native = Vec::with_capacity(started.len());
        for ((pool, info), endpoint) in started.iter().zip(endpoints) {
            let Some(http) = NativeHttp::discover(
                endpoint,
                info,
                AbortRpc::new(pool.control_client()),
                self.transport.connect_attempt_timeout,
                self.native_http_max_event_bytes,
            )?
            else {
                return Ok(None);
            };
            native.push(http);
        }
        let ready = native
            .iter()
            .map(|http| http.await_ready(deadline, self.transport.retry_interval));
        if let Err(error) = futures::future::try_join_all(ready).await {
            tracing::warn!(
                %error,
                "SGLang native HTTP generation is unavailable; continuing with gRPC"
            );
            return Ok(None);
        }
        let checks = native
            .iter()
            .map(|http| http.check_language_only(self.route_to_encoder, deadline));
        futures::future::try_join_all(checks).await?;
        Ok(Some(native))
    }
}

impl SglangConnection {
    /// The connection whose one entry is `description` over `service`, with a
    /// task that reports SGLang lost once `serving` resolves with the reason.
    /// The task is the only thing a `connect` leaves running, so this is its
    /// last step, after its last wait.
    fn serve(
        description: Description,
        kv_events: Vec<KvEventSource>,
        service: Service,
        serving: impl Future<Output = String> + Send + 'static,
    ) -> Self {
        let stop = CancellationToken::new();
        let entry = Entry::new(
            description,
            EntryServing::Tokens(Arc::new(SglangServing {
                service,
                stop: stop.clone(),
            })),
        )
        .with_kv_events(kv_events);
        let connection = Self {
            entries: EntryList::new(vec![entry]),
            stop,
            lost: CancellationToken::new(),
            lost_reason: Arc::default(),
            is_closed: AtomicBool::new(false),
        };
        let (stopped, lost) = (connection.stop.clone(), connection.lost.clone());
        let reason = Arc::clone(&connection.lost_reason);
        tokio::spawn(async move {
            tokio::select! {
                _ = stopped.cancelled() => {}
                why = serving => {
                    let _ = reason.set(why);
                    lost.cancel();
                }
            }
        });
        connection
    }
}

#[async_trait]
impl EngineConnection for SglangConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        let reason = self.lost_reason.get().map_or("unknown", String::as_str);
        client::engine_shutdown(format!("SGLang engine lost: {reason}"))
    }

    async fn close(&self) {
        if self.is_closed.swap(true, Ordering::SeqCst) {
            return;
        }
        self.stop.cancel();
        tracing::info!("sglang sidecar shutdown complete");
    }
}

impl Drop for SglangConnection {
    /// A host can drop a connection with no `close`.
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

#[async_trait]
impl Serving<Tokens> for SglangServing {
    async fn call(
        &self,
        head: TokenHead,
        mut input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        let request = head.join_first(&mut input).await?;
        let stop = self.stop.child_token();
        let stream = match &self.service {
            Service::Encoder(encoder) => encoder.encode(request, ctx, stop)?,
            Service::Language(language) => language.generate(request, ctx, stop)?,
        };
        Ok(((), stream))
    }
}

impl Language {
    /// Send the request to the listener of its DP rank, over native HTTP
    /// `/generate` when the request carries that payload and over gRPC
    /// otherwise.
    fn generate(
        self: &Arc<Self>,
        mut request: PreprocessedRequest,
        ctx: CallContext,
        cancel: CancellationToken,
    ) -> Result<ReplyStream<LLMEngineOutput>, DynamoError> {
        // The abort goes by the rid of this call's dispatch, on the listener
        // that runs it, whether the call opens through gRPC or native HTTP.
        // The dispatch is recorded under the address of this context.
        let (language, context) = (Arc::clone(self), ctx.inner_arc());
        ctx.on_abort(move || {
            let (language, context) = (Arc::clone(&language), Arc::clone(&context));
            async move {
                language
                    .listeners
                    .abort(&context, language.abort_timeout)
                    .await;
            }
        });

        let encode = encoder::validate_consumer(&request, ctx.id(), self.route_to_encoder)?;
        let mode = self.mode;
        let listeners = &self.listeners;
        let dispatch = listeners.select(&request, mode)?;
        let listener = &listeners.listeners[dispatch.index];
        let dispatched = match encode {
            // The encode worker addressed its parts to this rid, and SGLang
            // registers with the encoder under its rid.
            Some(suffix) => listeners.dispatch_as(ctx.inner_arc(), dispatch.index, suffix),
            None => listeners.dispatch(ctx.inner_arc(), dispatch.index),
        };
        tracing::debug!(
            request_id = %ctx.id(),
            rid = dispatched.rid(),
            dp_rank = listener.dp_rank,
            listener = %listener.endpoint,
            "dispatching to SGLang listener"
        );
        let target = Target {
            bootstrap_host: self.bootstrap_host.as_deref(),
            bootstrap_port: listener.bootstrap_port,
            prefill_rank: dispatch.prefill_rank,
            global_dp_size: listeners.global_dp_size,
        };
        if let Some(native_request) =
            native_http::request(&request, dispatched.rid(), mode, target)?
        {
            let native_http = listener.native_http.clone().ok_or_else(|| {
                client::invalid_argument(
                    "native SGLang Generate is unavailable because no ready incremental HTTP endpoint was discovered",
                )
            })?;
            let stream = native_http.generate(native_request, ctx, cancel);
            return Ok(dispatched.attach(stream));
        }
        if request.stop_conditions.max_tokens.is_none() {
            request.stop_conditions.max_tokens = omitted_max_tokens_default(
                self.combined_token_limit,
                request.token_ids.len(),
                request.stop_conditions.min_tokens,
            );
        }
        let channel = listener.pool.stream_channel();

        let prompt_tokens = request.token_ids.len() as u32;
        let return_tokens_as_ids = request
            .output_options
            .return_tokens_as_token_ids
            .unwrap_or(false);
        let (grpc_request, rendezvous) =
            build_generate_request(&request, dispatched.rid(), mode, target)?;
        let is_prefill = mode.is_prefill();
        let mut prefill_handoff = if is_prefill { rendezvous } else { None };
        let mut converter = ResponseConverter::new(
            is_prefill,
            return_tokens_as_ids,
            request.stop_conditions,
            prompt_tokens,
        );

        Ok(dispatched.attach(Box::pin(async_stream::stream! {
            if ctx.is_stopped() || cancel.is_cancelled() {
                yield Ok(LLMEngineOutput::cancelled().with_usage(usage(prompt_tokens, 0)));
                return;
            }
            let shutdown = cancel.clone();
            let stopped_ctx = ctx.inner_arc();
            let mut request_cancellation = Box::pin(async move { stopped_ctx.stopped().await });
            let mut shutdown_cancellation = Box::pin(async move { cancel.cancelled().await });

            let opened = tokio::select! {
                biased;
                _ = &mut request_cancellation => None,
                _ = &mut shutdown_cancellation => None,
                response = client::generate(channel, grpc_request) => Some(response),
            };
            let Some(opened) = opened else {
                yield Ok(LLMEngineOutput::cancelled().with_usage(usage(prompt_tokens, 0)));
                return;
            };
            let mut stream = match opened {
                Ok(response) => response.into_inner(),
                Err(status) => {
                    yield Err(client::stream_status_to_dynamo("Generate", status));
                    return;
                }
            };
            if is_prefill {
                let Some(handoff) = prefill_handoff.take() else {
                    yield Err(client::protocol_error(
                        "SGLang gRPC prefill request is missing disaggregated params",
                    ));
                    return;
                };
                // Publish the handoff only after the gRPC transport opens the
                // response stream so decode can rendezvous while prefill runs.
                yield Ok(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(handoff)),
                    ..Default::default()
                });
            }

            loop {
                tokio::select! {
                    biased;
                    _ = &mut request_cancellation => {
                        yield Ok(LLMEngineOutput::cancelled().with_usage(converter.usage()));
                        break;
                    }
                    _ = &mut shutdown_cancellation => {
                        yield Ok(LLMEngineOutput::cancelled().with_usage(converter.usage()));
                        break;
                    }
                    message = stream.message() => {
                        let item = match message {
                            Ok(Some(item)) => item,
                            Ok(None) => {
                                yield Err(client::engine_shutdown(
                                    "SGLang closed Generate before a finished response",
                                ));
                                break;
                            }
                            Err(status) => {
                                yield Err(client::stream_status_to_dynamo("Generate", status));
                                break;
                            }
                        };
                        match item.item {
                            Some(pb::generate_stream_item::Item::Frame(frame)) => {
                                match converter.frame(frame) {
                                    Ok(FrameOutput::Skip) => {}
                                    Ok(FrameOutput::Delta(output)) => yield Ok(output),
                                    Ok(FrameOutput::Terminal(output)) => {
                                        yield Ok(output);
                                        break;
                                    }
                                    Err(error) => {
                                        yield Err(error);
                                        break;
                                    }
                                }
                            }
                            // SGLang ends a request's stream after its error item.
                            Some(pb::generate_stream_item::Item::Error(error)) => {
                                let is_cancelled = ctx.is_stopped() || shutdown.is_cancelled();
                                yield converter.stream_error(&error, is_cancelled);
                                break;
                            }
                            None => {
                                yield Err(client::protocol_error(
                                    "SGLang Generate stream item has neither a frame nor an error",
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        })))
    }
}

pub(crate) fn discovery_bootstrap_port(discovery: &EngineInfo) -> Result<Option<u16>, DynamoError> {
    discovery
        .disaggregation_bootstrap_port
        .map(|port| {
            u16::try_from(port).map_err(|_| {
                client::protocol_error(format!(
                    "SGLang disaggregation_bootstrap_port is out of range: {port}"
                ))
            })
        })
        .transpose()
        .and_then(|port| {
            port.filter(|port| *port != 0).map_or_else(
                || {
                    Err(client::protocol_error(
                        "prefill SGLang server did not report disaggregation_bootstrap_port",
                    ))
                },
                |port| Ok(Some(port)),
            )
        })
}

fn resolve_bootstrap_host(
    explicit: Option<&str>,
    fallback: BootstrapHostFallback,
    endpoint: &GrpcEndpoint,
    discovery: &EngineInfo,
) -> Result<Option<String>, DynamoError> {
    match fallback {
        BootstrapHostFallback::LocalAddress => {
            let local_host = dynamo_runtime::utils::local_ip_for_advertise();
            resolve_bootstrap_host_with_local(explicit, endpoint.as_str(), discovery, &local_host)
        }
        BootstrapHostFallback::EndpointHost => Ok(Some(
            explicit_or_reported_bootstrap_host(explicit, discovery)
                .unwrap_or_else(|| endpoint.authority_host().to_string()),
        )),
    }
}

/// The caller's bootstrap host, then a routable one SGLang reports: its
/// `host`, then its `dist_init_addr`.
fn explicit_or_reported_bootstrap_host(
    explicit: Option<&str>,
    discovery: &EngineInfo,
) -> Option<String> {
    if let Some(host) = explicit.filter(|host| !host.trim().is_empty()) {
        return Some(host.trim().to_string());
    }
    let from_server = discovery
        .host
        .as_deref()
        .filter(|host| is_routable_host(host));
    if let Some(host) = from_server {
        return Some(host.trim().to_string());
    }
    discovery
        .dist_init_addr
        .as_deref()
        .and_then(host_from_address)
        .filter(|host| is_routable_host(host))
}

fn resolve_bootstrap_host_with_local(
    explicit: Option<&str>,
    endpoint: &str,
    discovery: &EngineInfo,
    local_host: &str,
) -> Result<Option<String>, DynamoError> {
    if let Some(host) = explicit_or_reported_bootstrap_host(explicit, discovery) {
        return Ok(Some(host));
    }
    if is_routable_host(local_host) {
        return Ok(Some(local_host.to_string()));
    }
    let from_endpoint = url::Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .filter(|host| is_routable_host(host));
    from_endpoint.map(Some).ok_or_else(|| {
        client::invalid_argument(
            "could not derive a routable prefill bootstrap host; set `bootstrap_host` (`--bootstrap-host` on the sidecar)",
        )
    })
}

fn host_from_address(address: &str) -> Option<String> {
    let candidate = if address.contains("://") {
        address.to_string()
    } else {
        format!("tcp://{address}")
    };
    url::Url::parse(&candidate)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
}

fn is_routable_host(host: &str) -> bool {
    let host = host.trim().trim_matches(&['[', ']'][..]);
    if host.is_empty()
        || host.eq_ignore_ascii_case("localhost")
        || host.to_ascii_lowercase().ends_with(".localhost")
    {
        return false;
    }
    host.parse::<IpAddr>()
        .map(|address| !address.is_loopback() && !address.is_unspecified())
        .unwrap_or(true)
}

/// The class of an error of the worker group. The time limit of the lookup
/// can pass at a later `connect`, so a host must not read it as a wrong
/// setting. Each other error is a wrong setting.
fn worker_group_error(error: anyhow::Error) -> DynamoError {
    match error.downcast_ref::<client::RendezvousTimeout>() {
        Some(timeout) => client::connection_timeout(timeout.to_string()),
        None => client::invalid_argument(error.to_string()),
    }
}

/// The KV-event publishers of every listener of the node. Each must publish
/// at the registered block size; the worker group is published for
/// multi-node deployments.
async fn discover_kv_event_sources(
    node: &NodeInfo,
    description: &mut Description,
    deadline: Instant,
) -> Result<Vec<DiscoveredKvEventSource>, DynamoError> {
    let metadata = &node.kv_events;
    let tokens = description
        .tokens
        .as_ref()
        .ok_or_else(|| client::invalid_argument("KV sources require LLM registration"))?;
    metadata
        .validate_registration(tokens.kv_cache_block_size)
        .map_err(|error| client::invalid_argument(error.to_string()))?;
    if let Some(group_id) = metadata
        .worker_group_id(deadline)
        .await
        .map_err(worker_group_error)?
    {
        description
            .runtime_data
            .insert(WORKER_GROUP_KEY.into(), group_id.into());
    }
    let sources: Vec<_> = metadata
        .kv_event_sources
        .iter()
        .map(|source| DiscoveredKvEventSource {
            endpoint: source.endpoint.clone(),
            topic: source.topic.clone(),
            dp_rank: source.dp_rank,
        })
        .collect();
    if !sources.is_empty() {
        tracing::info!(
            sources = sources.len(),
            "discovered SGLang ZMQ KV-event sources"
        );
    }
    Ok(sources)
}

/// Context length minus the speculative draft-token reserve, which SGLang
/// counts against the context once `max_new_tokens` is set. `None` when the
/// reserve is unknown.
fn combined_token_limit(discovery: &EngineInfo) -> Option<u32> {
    discovery
        .context_length?
        .checked_sub(discovery.num_reserved_tokens?)
}

/// EAGLE reserves at least one draft-token slot per request, so a server that
/// reports none predates the field and the reserve is unknown.
fn lacks_draft_reserve(discovery: &EngineInfo) -> bool {
    sglang_eagle_enabled(discovery.speculative_algorithm.as_deref())
        && discovery.num_reserved_tokens.is_none()
}

/// SGLang holds a request's grammar until its reasoning parser sees the end of thinking.
fn sglang_gates_reasoning(discovery: &EngineInfo) -> bool {
    discovery.reasoning_parser.is_some() && !discovery.skip_tokenizer_init
}

/// SGLang rejects token overflow unless `allow_auto_truncate` is set.
fn sglang_token_budget(discovery: &EngineInfo) -> Option<TokenBudget> {
    let truncates = discovery.allow_auto_truncate;
    Some(TokenBudget {
        combined_limit: combined_token_limit(discovery)?,
        reject_prompt_overflow: !truncates,
        reject_total_overflow: !truncates,
    })
}

/// SGLang's gRPC bridge turns an unset `max_new_tokens` into its 128-token
/// default, so ask for the room left in the context. Leave it unset when that
/// room cannot hold `min_tokens`, and SGLang clamps the request itself.
fn omitted_max_tokens_default(
    combined_token_limit: Option<u32>,
    prompt_len: usize,
    min_tokens: Option<u32>,
) -> Option<u32> {
    combined_token_limit?
        .checked_sub(u32::try_from(prompt_len).ok()?)
        .filter(|remaining| *remaining >= min_tokens.unwrap_or(0).max(1))
}

/// What the frontend's SGLang format needs to continue migrated requests.
/// All listeners of a node share one engine launch, so one listener's
/// settings describe them all.
fn generate_engine_info(engine: &EngineInfo) -> serde_json::Value {
    let preferred = engine
        .preferred_sampling_params
        .as_deref()
        .filter(|json| !json.is_empty())
        .map(|json| {
            // An unparsable value stays a string, and the frontend refuses to migrate.
            serde_json::from_str::<serde_json::Value>(json).unwrap_or_else(|_| json.into())
        });
    serde_json::json!({
        "preferred_sampling_params": preferred,
        "skip_tokenizer_init": engine.skip_tokenizer_init,
        "combined_token_limit": combined_token_limit(engine),
    })
}

/// What the node's one entry serves: the start listener's identity and
/// limits, the least KV capacity of any listener, and DP ranks
/// `[start_rank, start_rank + size)`, with the worker settings `worker`.
fn build_description(
    node: &NodeInfo,
    mode: DisaggregationMode,
    bootstrap_host: Option<String>,
    bootstrap_port: Option<u16>,
    worker: WorkerConfig,
) -> Result<Description, DynamoError> {
    let discovery = &node.engine;
    let page_size = discovery.page_size;
    let kv_cache_block_size = page_size.map(|size| size.saturating_mul(discovery.dcp_size));
    let max_total_tokens = discovery.max_total_num_tokens;
    let total_kv_blocks = match (max_total_tokens, page_size) {
        (Some(tokens), Some(page_size)) if page_size > 0 => {
            Some(tokens.saturating_add(u64::from(page_size) - 1) / u64::from(page_size))
        }
        _ => None,
    };
    let max_num_seqs = discovery.max_num_seqs;
    let max_num_batched_tokens = discovery.max_prefill_tokens.or(max_total_tokens);

    if mode.is_prefill() && (bootstrap_host.is_none() || bootstrap_port.is_none()) {
        return Err(client::protocol_error(
            "prefill SGLang discovery did not provide a usable bootstrap address",
        ));
    }

    let enable_eagle = sglang_eagle_enabled(discovery.speculative_algorithm.as_deref());

    let mut runtime_data = HashMap::new();
    runtime_data.insert(
        "grpc_service".to_string(),
        Value::String(GRPC_SERVICE.to_string()),
    );
    if let Some(total_tokens) = discovery.native_offloading_capacity {
        runtime_data.insert(
            "native_offloading_capacity".to_string(),
            serde_json::json!({"total_tokens": total_tokens}),
        );
    }
    if sglang_gates_reasoning(discovery) {
        runtime_data.insert(
            TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY.to_string(),
            Value::Bool(true),
        );
    }
    if let Some(token_budget) = sglang_token_budget(discovery) {
        runtime_data.insert(
            TOKEN_BUDGET_RUNTIME_KEY.to_string(),
            serde_json::to_value(token_budget).expect("token budget is serializable"),
        );
    }

    let mut description = Description::new(discovery.model_path.clone(), worker);
    description.served_model_name = discovery.served_model_name.clone();
    description.runtime_data = runtime_data;
    description.shapes = Shapes::ONE_IN_MANY_OUT;
    description.tokens = Some(TokenDescription {
        context_length: discovery.context_length,
        kv_cache_block_size,
        total_kv_blocks,
        max_num_seqs,
        max_num_batched_tokens,
        max_gpu_lora_count: None,
        data_parallel_size: Some(node.size),
        data_parallel_start_rank: Some(node.start_rank),
        enable_eagle,
        bootstrap_host: mode.is_prefill().then_some(bootstrap_host).flatten(),
        // With several DP ranks, register no port: the frontend then takes
        // the bootstrap address from the prefill's first response.
        bootstrap_port: (mode.is_prefill() && node.global_dp_size <= 1)
            .then_some(bootstrap_port)
            .flatten(),
    });
    Ok(description)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use tokio::time::Instant;

    use std::num::NonZeroUsize;

    use dynamo_backend_common::connection::{EngineTarget, HostKind};
    use dynamo_backend_common::structural_tag::StructuralTagFlag;
    use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
    use dynamo_backend_common::{BackendError, DynamoError, ErrorType, ModelInput, WorkerConfig};
    use dynamo_model_card::local_model::runtime_config::{StructuralTagConfig, StructuralTagScope};
    use serde_json::json;

    use super::{
        Bootstrap, BootstrapHostFallback, Description, DisaggregationMode, DiscoveredKvEventSource,
        EngineInfo, SglangEncoderOptions, SglangEngineOptions, WORKER_GROUP_KEY,
        combined_token_limit, discovery_bootstrap_port, end_at, is_routable_host,
        lacks_draft_reserve, omitted_max_tokens_default, resolve_bootstrap_host,
        resolve_bootstrap_host_with_local, sglang_eagle_enabled,
    };
    use crate::client;
    use crate::discovery;
    use crate::node::node_of;
    use crate::plugin::bootstrap_host_fallback;
    use crate::proto as pb;

    /// The description of one listener's node.
    fn build_description(
        info: &EngineInfo,
        mode: DisaggregationMode,
        bootstrap_host: Option<String>,
        bootstrap_port: Option<u16>,
    ) -> Result<Description, DynamoError> {
        super::build_description(
            &node_of(std::slice::from_ref(info), DisaggregationMode::Aggregated)?,
            mode,
            bootstrap_host,
            bootstrap_port,
            WorkerConfig::default(),
        )
    }

    async fn discover_kv_event_sources(
        info: &EngineInfo,
        description: &mut Description,
        deadline: Instant,
    ) -> Result<Vec<DiscoveredKvEventSource>, DynamoError> {
        super::discover_kv_event_sources(
            &node_of(std::slice::from_ref(info), DisaggregationMode::Aggregated)?,
            description,
            deadline,
        )
        .await
    }

    /// The discovery RPC responses of one engine.
    struct Reported {
        model: pb::GetModelInfoResponse,
        server: pb::GetServerInfoResponse,
        deployment: pb::DeploymentInfo,
    }

    fn try_discovery(update: impl FnOnce(&mut Reported)) -> Result<EngineInfo, DynamoError> {
        let mut reported = Reported {
            model: pb::GetModelInfoResponse {
                model_path: "model".into(),
                tokenizer_path: "tokenizer".into(),
                ..Default::default()
            },
            server: pb::GetServerInfoResponse {
                incremental_streaming_output: true,
                ..Default::default()
            },
            deployment: pb::DeploymentInfo {
                nnodes: 1,
                dp_size: 1,
                dcp_size: 1,
                ..Default::default()
            },
        };
        update(&mut reported);
        let Reported {
            model,
            mut server,
            deployment,
        } = reported;
        server.deployment_info = Some(deployment);
        discovery::engine_info(discovery::parse_discovery(model, server, Vec::new())?)
    }

    /// The engine's view of discovery responses that `update` rewrites.
    fn discovery(update: impl FnOnce(&mut Reported)) -> EngineInfo {
        try_discovery(update).unwrap()
    }

    #[test]
    fn generate_engine_info_advertises_the_launch_settings() {
        let info = discovery(|reported| {
            reported.model.preferred_sampling_params = Some(r#"{"max_new_tokens": 9}"#.into());
            reported.server.skip_tokenizer_init = true;
            reported.server.max_context_length = 4096;
            reported.server.num_reserved_tokens = 4;
        });
        assert_eq!(
            super::generate_engine_info(&info),
            json!({
                "preferred_sampling_params": {"max_new_tokens": 9},
                "skip_tokenizer_init": true,
                "combined_token_limit": 4092,
            })
        );
        for (raw, advertised) in [("", json!(null)), ("not json", json!("not json"))] {
            let info = discovery(|reported| {
                reported.model.preferred_sampling_params = Some(raw.into());
            });
            assert_eq!(
                super::generate_engine_info(&info)["preferred_sampling_params"],
                advertised
            );
        }
    }

    /// The fallback of a sidecar target, for the tests that do not read it:
    /// none of them reaches the fallback of the bootstrap host.
    const FALLBACK: BootstrapHostFallback = BootstrapHostFallback::LocalAddress;

    fn options() -> SglangEngineOptions {
        let endpoint = GrpcEndpoint::parse("worker.example:30001", "--grpc-endpoint").unwrap();
        SglangEngineOptions {
            transport: GrpcTransportConfig {
                connections: NonZeroUsize::new(3).unwrap(),
                connect_attempt_timeout: Duration::from_secs(7),
                retry_interval: Duration::from_secs(2),
                startup_deadline: Duration::from_secs(11),
            },
            worker: WorkerConfig {
                namespace: "test-namespace".into(),
                component: "custom-component".into(),
                endpoint: "tokens".into(),
                endpoint_types: "completions".into(),
                custom_jinja_template: Some("template.jinja".into()),
                exclude_tools_when_tool_choice_none: false,
                enable_rl: true,
                ..WorkerConfig::default()
            },
            ..SglangEngineOptions::new(endpoint)
        }
    }

    #[test]
    fn worker_preserves_options_and_uses_discovered_identity_and_role() {
        for (mode, component) in [("aggregated", "custom-component"), ("decode", "backend")] {
            let mut options = options();
            // SGLang's reported role wins over the caller's.
            options.worker.disaggregation_mode = DisaggregationMode::Prefill;
            let mut discovery = discovery(|reported| {
                reported.server.disaggregation_mode = mode.into();
            });
            discovery.served_model_name = Some("public-model".into());
            let bootstrap = Bootstrap::from_discovered(options, FALLBACK, discovery).unwrap();
            let config = &bootstrap.worker;

            assert_eq!(config.namespace, "test-namespace");
            assert_eq!(config.component, component);
            assert_eq!(config.endpoint, "tokens");
            assert_eq!(config.endpoint_types, "completions");
            assert_eq!(
                config.custom_jinja_template.as_deref(),
                Some(std::path::Path::new("template.jinja"))
            );
            assert_eq!(config.model_name, "tokenizer");
            assert_eq!(config.served_model_name.as_deref(), Some("public-model"));
            assert!(matches!(config.model_input, ModelInput::Tokens));
            assert!(!config.exclude_tools_when_tool_choice_none);
            assert!(!config.route_to_encoder);
            assert!(config.enable_rl);
            assert_eq!(
                config.disaggregation_mode.as_str(),
                if mode == "aggregated" {
                    "agg"
                } else {
                    "decode"
                }
            );
            assert_eq!(bootstrap.disaggregation_mode, config.disaggregation_mode);
            assert_eq!(bootstrap.endpoint.as_str(), "http://worker.example:30001");
            assert_eq!(bootstrap.transport.connections.get(), 3);
            assert_eq!(bootstrap.transport.connect_attempt_timeout.as_secs(), 7);
            assert_eq!(bootstrap.transport.retry_interval.as_secs(), 2);
            assert_eq!(bootstrap.transport.startup_deadline.as_secs(), 11);
            assert!(bootstrap.bootstrap_host.is_none());
            assert!(
                matches!(&bootstrap.service, super::NativeService::Language(table) if table.len() == 1)
            );
        }
    }

    #[test]
    fn worker_parsers_prefer_cli_then_discovery() {
        for (cli_reasoning, cli_tools, expected_reasoning, expected_tools) in [
            (
                Some("cli-reasoning"),
                Some("cli-tools"),
                "cli-reasoning",
                "cli-tools",
            ),
            (Some("cli-reasoning"), None, "cli-reasoning", "native-tools"),
            (None, None, "native-reasoning", "native-tools"),
        ] {
            let mut options = options();
            options.worker.reasoning_parser = cli_reasoning.map(str::to_string);
            options.worker.tool_call_parser = cli_tools.map(str::to_string);
            let config = Bootstrap::from_discovered(
                options,
                FALLBACK,
                discovery(|reported| {
                    reported.model.reasoning_parser = Some("native-reasoning".into());
                    reported.model.tool_call_parser = Some("native-tools".into());
                }),
            )
            .unwrap()
            .worker;
            assert_eq!(config.reasoning_parser.as_deref(), Some(expected_reasoning));
            assert_eq!(config.tool_call_parser.as_deref(), Some(expected_tools));
        }
        for native in [Some(String::new()), None] {
            let config = Bootstrap::from_discovered(
                options(),
                FALLBACK,
                discovery(|reported| {
                    reported.model.reasoning_parser = native.clone();
                    reported.model.tool_call_parser = native;
                }),
            )
            .unwrap()
            .worker;
            assert!(config.reasoning_parser.is_none());
            assert!(config.tool_call_parser.is_none());
        }
    }

    #[test]
    fn structural_tags_are_on_unless_the_caller_says_otherwise() {
        let resolved = |flag: Option<StructuralTagFlag>| {
            let mut options = options();
            options.structural_tag = flag;
            let bootstrap =
                Bootstrap::from_discovered(options, FALLBACK, discovery(|_| {})).unwrap();
            bootstrap.worker.structural_tag
        };
        // No setting: on, as the sidecar is without `--dyn-structural-tag`.
        assert_eq!(resolved(None).unwrap().scope, StructuralTagScope::Always);
        // An explicit `false` is not the same as no setting.
        assert_eq!(resolved(Some(StructuralTagFlag(None))), None);
        let explicit = StructuralTagConfig {
            tool_arguments_any_order: true,
            ..Default::default()
        };
        assert_eq!(
            resolved(Some(StructuralTagFlag(Some(explicit.clone())))),
            Some(explicit)
        );
    }

    /// Options for an encode worker, whose endpoint nothing answers at.
    fn encoder_options(encoder: SglangEncoderOptions) -> SglangEngineOptions {
        let mut options = options();
        options.endpoint = GrpcEndpoint::parse("encoder.example:30002", "--grpc-endpoint").unwrap();
        options.worker.disaggregation_mode = DisaggregationMode::Encode;
        options.encoder = encoder;
        options
    }

    /// Longer than the startup deadline of the options, so that deadline is
    /// the time budget of `connect`.
    const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

    async fn connect_error(options: SglangEngineOptions) -> DynamoError {
        let Err(error) = super::connect(options, FALLBACK, CONNECT_TIMEOUT).await else {
            panic!("the options must be rejected");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        error
    }

    /// What `connect` makes of the options of an encode worker before it
    /// waits for the encoder.
    fn encoder_bootstrap(encoder: SglangEncoderOptions) -> Bootstrap {
        let options = encoder_options(encoder);
        options.validate().unwrap();
        Bootstrap::from_encoder_options(options).unwrap()
    }

    /// The native encoder has no discovery RPCs, so the worker settings of an
    /// encode worker come from its options, without contacting the encoder.
    #[tokio::test]
    async fn encode_mode_registers_an_independent_encode_worker_from_its_options() {
        let bootstrap = encoder_bootstrap(SglangEncoderOptions {
            model_path: Some("native-model".into()),
            tokenizer_path: Some("native-tokenizer".into()),
            served_model_name: Some("chat-model".into()),
            advertise_endpoint: None,
        });
        let config = &bootstrap.worker;
        assert!(matches!(
            bootstrap.service,
            super::NativeService::Encoder(_)
        ));
        assert_eq!(bootstrap.disaggregation_mode, DisaggregationMode::Encode);
        assert_eq!(config.disaggregation_mode, DisaggregationMode::Encode);
        assert_eq!(config.namespace, "test-namespace");
        assert_eq!(config.component, "encode");
        assert_eq!(config.model_name, "native-tokenizer");
        assert_eq!(config.served_model_name.as_deref(), Some("chat-model"));
        assert!(matches!(config.model_input, ModelInput::Tokens));
        assert!(!config.route_to_encoder);

        let config = encoder_bootstrap(SglangEncoderOptions {
            model_path: Some("native-model".into()),
            ..Default::default()
        })
        .worker;
        assert_eq!(config.model_name, "native-model");
        assert!(config.served_model_name.is_none());
    }

    #[tokio::test]
    async fn encode_mode_rejects_options_it_cannot_serve() {
        // The native encoder reports no model, so the caller must name it.
        for model_path in [None, Some("  ".to_string())] {
            let error = connect_error(encoder_options(SglangEncoderOptions {
                model_path,
                ..Default::default()
            }))
            .await;
            assert!(
                error.to_string().contains("--encoder-model-path"),
                "{error}"
            );
        }

        let mut routed = encoder_options(SglangEncoderOptions {
            model_path: Some("model".into()),
            ..Default::default()
        });
        routed.worker.route_to_encoder = true;
        let error = connect_error(routed).await;
        assert!(error.to_string().contains("--route-to-encoder"), "{error}");

        let wildcard = encoder_options(SglangEncoderOptions {
            model_path: Some("model".into()),
            advertise_endpoint: Some("0.0.0.0:30002".into()),
            ..Default::default()
        });
        let error = connect_error(wildcard).await;
        assert!(error.to_string().contains("wildcard"), "{error}");
    }

    /// Reaching discovery would spend the startup deadline at the fixture's
    /// unanswered endpoint and fail as a connection error.
    #[tokio::test]
    async fn encoder_options_are_refused_on_a_language_worker() {
        let mut options = options();
        options.encoder.model_path = Some("model".into());
        let error = connect_error(options).await;
        assert!(
            error.to_string().contains("--disaggregation-mode encode"),
            "{error}"
        );
    }

    #[test]
    fn route_to_encoder_requires_an_aggregated_worker() {
        for mode in ["aggregated", "prefill", "decode"] {
            let mut options = options();
            options.bootstrap_host = Some("prefill".into());
            options.worker.route_to_encoder = true;
            let info = discovery(|reported| {
                reported.server.disaggregation_mode = mode.into();
                reported.deployment.disaggregation_bootstrap_port = Some(4100);
            });
            match Bootstrap::from_discovered(options, FALLBACK, info) {
                Ok(bootstrap) => {
                    assert_eq!(mode, "aggregated");
                    assert!(bootstrap.route_to_encoder);
                    assert!(bootstrap.worker.route_to_encoder);
                }
                Err(error) => {
                    assert_ne!(mode, "aggregated");
                    assert_eq!(
                        error.error_type(),
                        ErrorType::Backend(BackendError::InvalidArgument)
                    );
                    assert!(error.to_string().contains("split prefill/decode"));
                }
            }
        }
    }

    #[tokio::test]
    async fn unrepresentable_startup_deadline_is_rejected_not_a_panic() {
        let mut options = options();
        options.transport.startup_deadline = Duration::MAX;
        let Err(error) = super::connect(options, FALLBACK, CONNECT_TIMEOUT).await else {
            panic!("a startup deadline past the clock's range must be rejected");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("gRPC startup deadline"));
    }

    #[tokio::test]
    async fn zero_retry_interval_is_rejected_before_discovery() {
        let mut options = options();
        options.transport.retry_interval = Duration::ZERO;
        // Reaching discovery would retry the fixture's unanswered endpoint
        // without a pause until the startup deadline.
        let Err(error) = super::connect(options, FALLBACK, CONNECT_TIMEOUT).await else {
            panic!("a zero retry interval must be rejected");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("retry_interval"), "{error}");
    }

    #[test]
    fn discovery_defers_start_time_validation() {
        // `connect` reports these where it resolves them, after the
        // bootstrap, so bootstrap construction still succeeds.
        let info = discovery(|reported| {
            reported.server.port = 65_536;
            reported.deployment.nnodes = 2;
        });
        Bootstrap::from_discovered(options(), FALLBACK, info.clone()).unwrap();
        let port_error = info.http_port.as_ref().unwrap().as_ref().unwrap_err();
        assert!(port_error.to_string().contains("GetServerInfo.port"));
        let kv_error = info.kv_events.as_ref().unwrap_err();
        assert!(
            kv_error
                .to_string()
                .contains("multinode deployments require dist_init_addr")
        );
        // `connect` reports the KV error when it joins the node's listeners.
        assert!(node_of(&[info], DisaggregationMode::Aggregated).is_err());
    }

    /// One worker covers every listener of the node: their contiguous DP
    /// ranks and the least KV capacity; a prefill with several DP ranks
    /// registers no bootstrap port.
    #[test]
    fn node_registration_covers_every_listener() {
        let listener = |rank: u32| {
            discovery(|reported| {
                let offset = rank - 2;
                reported.server.port = 30_000 + offset;
                reported.server.max_total_num_tokens = Some(1024 - u64::from(offset) * 64);
                reported.server.disaggregation_mode = "prefill".into();
                reported.deployment.dp_size = 4;
                reported.deployment.dp_rank = Some(rank);
                reported.deployment.page_size = Some(64);
                reported.deployment.enable_dp_attention = true;
                reported.deployment.max_running_requests = Some(256);
                reported.deployment.disaggregation_bootstrap_port = Some(30_000 + offset);
                reported.deployment.node_listeners = (0..2)
                    .map(|offset| pb::NodeRustListener {
                        port_offset: offset,
                        dp_rank: 2 + offset,
                        http_port: 30_000 + offset,
                        grpc_port: Some(30_010 + offset),
                    })
                    .collect();
            })
        };
        let node = node_of(&[listener(2), listener(3)], DisaggregationMode::Prefill).unwrap();
        assert_eq!(node.global_dp_size, 4);
        let description = super::build_description(
            &node,
            DisaggregationMode::Prefill,
            Some("prefill.example".into()),
            node.bootstrap_ports[0],
            WorkerConfig::default(),
        )
        .unwrap();
        let llm = description.tokens.unwrap();
        assert_eq!(
            (llm.data_parallel_start_rank, llm.data_parallel_size),
            (Some(2), Some(2))
        );
        // ceil(960 / 64): the smaller listener's capacity.
        assert_eq!(llm.total_kv_blocks, Some(15));
        // 256 launch-wide over four attention-DP ranks.
        assert_eq!(llm.max_num_seqs, Some(64));
        // Several DP ranks: no registered port, so the frontend takes each
        // prefill's own.
        assert_eq!(llm.bootstrap_port, None);
    }

    #[test]
    fn bootstrap_port_requires_a_nonzero_u16() {
        for (value, expected) in [(1, 1), (65535, u16::MAX)] {
            assert_eq!(
                discovery_bootstrap_port(&discovery(|reported| {
                    reported.deployment.disaggregation_bootstrap_port = Some(value);
                }))
                .unwrap(),
                Some(expected)
            );
        }
        for value in [None, Some(0), Some(65536)] {
            let error = discovery_bootstrap_port(&discovery(|reported| {
                reported.deployment.disaggregation_bootstrap_port = value;
            }))
            .unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::Unknown)
            );
            assert!(error.to_string().contains("disaggregation_bootstrap_port"));
        }
    }

    /// The bootstrap host candidates discovery reports.
    fn hosts(host: &str, dist_init_addr: Option<&str>) -> EngineInfo {
        discovery(|reported| {
            reported.server.host = host.into();
            reported.deployment.dist_init_addr = dist_init_addr.map(str::to_string);
        })
    }

    #[test]
    fn bootstrap_host_falls_back_to_remote_endpoint_and_preserves_ipv6() {
        for (info, endpoint, expected) in [
            (
                hosts("localhost", Some("worker.localhost:20000")),
                "http://remote.example:30001",
                "remote.example",
            ),
            (
                hosts("", Some("tcp://[2001:db8::1]:20000")),
                "http://127.0.0.1:30001",
                "[2001:db8::1]",
            ),
        ] {
            let host =
                resolve_bootstrap_host_with_local(Some(" "), endpoint, &info, "::1").unwrap();
            assert_eq!(host.as_deref(), Some(expected));
        }
    }

    #[test]
    fn registration_preserves_identity_and_optional_limits() {
        let mut info = discovery(|reported| {
            reported.server.max_context_length = 4096;
            reported.server.max_total_num_tokens = Some(512);
            reported.deployment.max_prefill_tokens = 128;
            reported.deployment.max_running_requests = Some(32);
        });
        info.served_model_name = Some("public-model".into());
        let config = build_description(&info, DisaggregationMode::Aggregated, None, None).unwrap();
        assert_eq!(config.model, "model");
        assert_eq!(config.served_model_name.as_deref(), Some("public-model"));
        assert_eq!(
            config.runtime_data.get("grpc_service"),
            Some(&json!("sglang.api.v1.SglangService"))
        );
        let llm = config.tokens.unwrap();
        assert_eq!(llm.context_length, Some(4096));
        assert_eq!(llm.max_num_batched_tokens, Some(128));
        assert_eq!(llm.max_num_seqs, Some(32));
        assert_eq!(llm.kv_cache_block_size, None);
        assert_eq!(llm.total_kv_blocks, None);

        // Zero is proto3's unset prefill limit.
        let info = discovery(|reported| {
            reported.server.max_total_num_tokens = Some(512);
        });
        assert_eq!(
            build_description(&info, DisaggregationMode::Aggregated, None, None)
                .unwrap()
                .tokens
                .unwrap()
                .max_num_batched_tokens,
            Some(512)
        );
        let llm = build_description(
            &discovery(|_| {}),
            DisaggregationMode::Aggregated,
            None,
            None,
        )
        .unwrap()
        .tokens
        .unwrap();
        assert_eq!(
            (
                llm.context_length,
                llm.max_num_seqs,
                llm.max_num_batched_tokens
            ),
            (None, None, None)
        );
        assert_eq!(
            (llm.data_parallel_start_rank, llm.data_parallel_size),
            (Some(0), Some(1))
        );
    }

    #[test]
    fn registration_requires_bootstrap_address_only_for_prefill() {
        for (host, port) in [
            (None, None),
            (Some("prefill.example"), None),
            (None, Some(8998)),
        ] {
            let error = build_description(
                &discovery(|_| {}),
                DisaggregationMode::Prefill,
                host.map(str::to_string),
                port,
            )
            .unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::Unknown)
            );
            assert!(error.to_string().contains("usable bootstrap address"));
        }
        for mode in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Decode,
            DisaggregationMode::Prefill,
        ] {
            let llm = build_description(
                &discovery(|_| {}),
                mode,
                Some("prefill.example".into()),
                Some(8998),
            )
            .unwrap()
            .tokens
            .unwrap();
            assert_eq!(
                llm.bootstrap_host.as_deref(),
                mode.is_prefill().then_some("prefill.example")
            );
            assert_eq!(llm.bootstrap_port, mode.is_prefill().then_some(8998));
        }
    }

    #[tokio::test]
    async fn kv_event_sources_match_registration_and_publish_the_worker_group() {
        // Node 0 of a two-node tensor-parallel deployment with one DP rank.
        let info = |block_size: u32, sources: bool| {
            discovery(|reported| {
                reported.deployment.nnodes = 2;
                reported.deployment.page_size = Some(64);
                reported.deployment.dcp_size = 2;
                reported.deployment.dist_init_addr = Some("127.0.0.1:2345".into());
                if sources {
                    reported.deployment.kv_event_sources = vec![pb::KvEventSource {
                        dp_rank: 0,
                        endpoint: "tcp://127.0.0.1:5557".into(),
                        topic: "kv".into(),
                        block_size,
                    }];
                }
            })
        };
        async fn resolve(
            info: EngineInfo,
        ) -> Result<(Vec<DiscoveredKvEventSource>, Description), DynamoError> {
            let mut config =
                build_description(&info, DisaggregationMode::Aggregated, None, None).unwrap();
            discover_kv_event_sources(&info, &mut config, Instant::now() + Duration::from_secs(1))
                .await
                .map(|sources| (sources, config))
        }

        let (sources, config) = resolve(info(128, true)).await.unwrap();
        assert_eq!(
            sources,
            [DiscoveredKvEventSource {
                endpoint: "tcp://127.0.0.1:5557".to_string(),
                topic: "kv".to_string(),
                dp_rank: 0,
            }]
        );
        assert_eq!(
            config.runtime_data[WORKER_GROUP_KEY],
            "dist_init:tcp://127.0.0.1:2345"
        );

        // An empty list is authoritative and still publishes the group.
        let (sources, config) = resolve(info(128, false)).await.unwrap();
        assert!(sources.is_empty());
        assert!(config.runtime_data.contains_key(WORKER_GROUP_KEY));

        let error = resolve(info(64, true)).await.unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("block_size does not match the registration"),
            "{error}"
        );

        // A single-node engine has no worker group.
        let (_, config) = resolve(discovery(|_| {})).await.unwrap();
        assert!(!config.runtime_data.contains_key(WORKER_GROUP_KEY));
    }

    /// The last timer of `connect` ends a wait that has no limit of its own, with a classed
    /// error that has the budget. A `connect` that ends first gives its own result.
    #[tokio::test]
    async fn connect_ends_at_its_budget_when_a_wait_has_no_limit_of_its_own() {
        let budget = Duration::from_millis(30);
        let started = Instant::now();
        let endless = std::future::pending::<Result<(), DynamoError>>();
        let error = end_at(started + budget, budget, endless).await.unwrap_err();
        assert!(started.elapsed() >= budget);
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert!(
            error
                .to_string()
                .contains("SGLang connect did not end within 30ms"),
            "{error}"
        );

        let later = Instant::now() + Duration::from_secs(60);
        let budget = Duration::from_secs(60);
        assert_eq!(end_at(later, budget, async { Ok(7) }).await.unwrap(), 7);
        let own = end_at(later, budget, async {
            Err::<(), _>(client::invalid_argument("its own error"))
        })
        .await
        .unwrap_err();
        assert_eq!(
            own.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    /// The lookup of the worker group has the deadline of `connect`. At the deadline the error
    /// has the class connection timeout, so a host connects again. A wrong rendezvous address
    /// is a configuration error.
    #[tokio::test]
    async fn the_time_limit_of_the_worker_group_lookup_is_not_a_configuration_error() {
        let two_nodes = |address: &str| {
            let address = address.to_string();
            discovery(move |reported| {
                reported.deployment.nnodes = 2;
                reported.deployment.dcp_size = 2;
                reported.deployment.dist_init_addr = Some(address.clone());
            })
        };
        async fn error_at(info: EngineInfo, deadline: Instant) -> DynamoError {
            let mut description =
                build_description(&info, DisaggregationMode::Aggregated, None, None).unwrap();
            discover_kv_event_sources(&info, &mut description, deadline)
                .await
                .unwrap_err()
        }

        let error = error_at(two_nodes("127.0.0.1:2345"), Instant::now()).await;
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::ConnectionTimeout)
        );
        assert!(
            error
                .to_string()
                .contains("rendezvous DNS startup deadline elapsed"),
            "{error}"
        );

        let later = Instant::now() + Duration::from_secs(1);
        let error = error_at(two_nodes("udp://127.0.0.1:2345"), later).await;
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("dist_init_addr must be a TCP address"),
            "{error}"
        );
    }

    #[test]
    fn eagle_enabled_tracks_sglang_is_eagle_predicate() {
        let algorithm = |value: Option<&str>| {
            discovery(|reported| {
                reported.deployment.speculative_algorithm = value.map(str::to_string);
            })
            .speculative_algorithm
        };
        for name in [
            "EAGLE",
            "eagle",
            "EAGLE3",
            "FROZEN_KV_MTP",
            "NEXTN",
            " Eagle ",
        ] {
            assert!(
                sglang_eagle_enabled(algorithm(Some(name)).as_deref()),
                "{name:?} keys the radix cache by bigrams and must advertise enable_eagle"
            );
        }
        for name in [None, Some("NONE"), Some("NGRAM"), Some("STANDALONE")] {
            assert!(
                !sglang_eagle_enabled(algorithm(name).as_deref()),
                "{name:?} must not advertise enable_eagle"
            );
        }
    }

    #[test]
    fn combined_token_limit_subtracts_the_reported_draft_reserve() {
        let limit = |context: u32, reserved: u64| {
            combined_token_limit(&discovery(|reported| {
                reported.server.max_context_length = context;
                reported.server.num_reserved_tokens = reserved;
            }))
        };
        assert_eq!(limit(4096, 0), Some(4096));
        assert_eq!(limit(4096, 4), Some(4092));
        assert_eq!(limit(4, 5), None);
        // Zero is proto3's unset context length.
        assert_eq!(limit(0, 0), None);
    }

    /// EAGLE reserves at least one draft-token slot, so an EAGLE server that
    /// reports none predates the field. Its reserve is unknown: no budget is
    /// published and omitted max_tokens keep SGLang's default, rather than a
    /// budget the draft tokens would overrun.
    #[test]
    fn eagle_without_a_reported_draft_reserve_publishes_no_budget() {
        let info = |algorithm: Option<&str>, reserved: u64| {
            discovery(|reported| {
                reported.server.max_context_length = 4096;
                reported.server.num_reserved_tokens = reserved;
                reported.deployment.speculative_algorithm = algorithm.map(str::to_string);
            })
        };
        let budget = |info: &EngineInfo| {
            build_description(info, DisaggregationMode::Aggregated, None, None)
                .unwrap()
                .runtime_data
                .remove("token_budget")
        };
        let old_eagle = info(Some("EAGLE"), 0);
        assert!(lacks_draft_reserve(&old_eagle));
        assert_eq!(combined_token_limit(&old_eagle), None);
        assert_eq!(budget(&old_eagle), None);

        assert!(!lacks_draft_reserve(&info(Some("EAGLE"), 4)));
        // Other algorithms reserve nothing, so zero is their real reserve.
        for algorithm in [None, Some("NGRAM")] {
            let info = info(algorithm, 0);
            assert!(!lacks_draft_reserve(&info), "{algorithm:?}");
            assert_eq!(combined_token_limit(&info), Some(4096), "{algorithm:?}");
            assert!(budget(&info).is_some(), "{algorithm:?}");
        }
    }

    #[test]
    fn reasoning_gate_follows_the_engine_reasoning_parser() {
        let gate = |parser: Option<&str>, skip_tokenizer_init: bool| {
            build_description(
                &discovery(|reported| {
                    reported.model.reasoning_parser = parser.map(str::to_string);
                    reported.server.skip_tokenizer_init = skip_tokenizer_init;
                }),
                DisaggregationMode::Aggregated,
                None,
                None,
            )
            .unwrap()
            .runtime_data
            .remove("tool_call_structural_tag_reasoning_gate")
        };
        assert_eq!(gate(Some("kimi_k2"), false), Some(json!(true)));
        for (parser, skip_tokenizer_init) in
            [(None, false), (Some(""), false), (Some("kimi_k2"), true)]
        {
            assert_eq!(
                gate(parser, skip_tokenizer_init),
                None,
                "{parser:?} {skip_tokenizer_init}"
            );
        }
    }

    #[test]
    fn token_budget_follows_sglang_auto_truncation() {
        let budget = |context: u32, reserved: u64, truncates: bool| {
            build_description(
                &discovery(|reported| {
                    reported.server.max_context_length = context;
                    reported.server.num_reserved_tokens = reserved;
                    reported.server.allow_auto_truncate = truncates;
                }),
                DisaggregationMode::Aggregated,
                None,
                None,
            )
            .unwrap()
            .runtime_data
            .remove("token_budget")
        };
        assert_eq!(
            budget(4096, 0, false),
            Some(json!({
                "combined_limit": 4096,
                "reject_prompt_overflow": true,
                "reject_total_overflow": true,
            }))
        );
        assert_eq!(
            budget(4096, 4, true),
            Some(json!({
                "combined_limit": 4092,
                "reject_prompt_overflow": false,
                "reject_total_overflow": false,
            }))
        );
        assert_eq!(budget(0, 0, false), None);
        assert_eq!(budget(4, 5, false), None);
    }

    #[test]
    fn omitted_max_tokens_default_fills_the_remaining_budget() {
        assert_eq!(omitted_max_tokens_default(Some(4096), 3, None), Some(4093));
        assert_eq!(omitted_max_tokens_default(Some(8), 3, Some(5)), Some(5));
        assert_eq!(omitted_max_tokens_default(Some(8), 3, Some(6)), None);
        assert_eq!(omitted_max_tokens_default(Some(3), 3, None), None);
        assert_eq!(omitted_max_tokens_default(None, 3, None), None);
    }

    #[test]
    fn registration_advertises_enable_eagle_for_eagle_servers() {
        let enable_eagle = |algorithm: Option<&str>| {
            build_description(
                &discovery(|reported| {
                    reported.deployment.speculative_algorithm = algorithm.map(str::to_string);
                    reported.deployment.page_size = Some(256);
                }),
                DisaggregationMode::Aggregated,
                None,
                None,
            )
            .unwrap()
            .tokens
            .unwrap()
            .enable_eagle
        };
        assert!(enable_eagle(Some("EAGLE")));
        assert!(!enable_eagle(None));
    }

    #[test]
    fn explicit_bootstrap_host_takes_precedence() {
        let host = resolve_bootstrap_host_with_local(
            Some("prefill.example"),
            "http://127.0.0.1:30001",
            &hosts("", Some("10.0.0.1:20000")),
            "10.0.0.2",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("prefill.example"));
    }

    #[test]
    fn server_host_precedes_dist_init_addr() {
        let host = resolve_bootstrap_host_with_local(
            None,
            "http://127.0.0.1:30001",
            &hosts("10.0.0.1", Some("10.0.0.2:20000")),
            "10.0.0.3",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("10.0.0.1"));
    }

    #[test]
    fn wildcard_server_host_uses_dist_init_addr() {
        let host = resolve_bootstrap_host_with_local(
            None,
            "http://127.0.0.1:30001",
            &hosts("0.0.0.0", Some("10.0.0.1:20000")),
            "10.0.0.2",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("10.0.0.1"));
    }

    #[test]
    fn loopback_endpoint_uses_routable_local_address() {
        let host = resolve_bootstrap_host_with_local(
            None,
            "http://127.0.0.1:30001",
            &hosts("", None),
            "10.0.0.2",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("10.0.0.2"));
    }

    #[test]
    fn endpoint_host_fallback_advertises_the_dialed_host() {
        let dialed = GrpcEndpoint::parse("[fd00::7]:30001", "--grpc-endpoint").unwrap();
        let host = |explicit: Option<&str>, info: EngineInfo| {
            resolve_bootstrap_host(
                explicit,
                BootstrapHostFallback::EndpointHost,
                &dialed,
                &info,
            )
            .unwrap()
            .unwrap()
        };
        // The caller's host, then a routable one SGLang reports, as for the
        // local-address fallback.
        assert_eq!(
            host(Some("prefill.example"), hosts("10.0.0.1", None)),
            "prefill.example"
        );
        assert_eq!(host(None, hosts("10.0.0.1", None)), "10.0.0.1");
        assert_eq!(host(None, hosts("", Some("10.0.0.2:20000"))), "10.0.0.2");
        // Otherwise the dialed host, in the bracketed form an address needs.
        assert_eq!(host(None, hosts("0.0.0.0", None)), "[fd00::7]");

        // The dialed host is used as it is given, never this process's
        // address: a loopback or Unix-socket endpoint advertises loopback, for
        // decode engines on SGLang's own host.
        for endpoint in ["127.0.0.1:30001", "unix:///run/sglang.sock"] {
            let dialed = GrpcEndpoint::parse(endpoint, "--grpc-endpoint").unwrap();
            let host = resolve_bootstrap_host(
                None,
                BootstrapHostFallback::EndpointHost,
                &dialed,
                &hosts("0.0.0.0", None),
            )
            .unwrap();
            assert_eq!(host.as_deref(), Some("127.0.0.1"), "{endpoint}");
        }
    }

    /// The rule of the one read of the host kind
    /// (`plugin::bootstrap_host_fallback`), from the target to the bootstrap
    /// host of a prefill engine. The engine reports no routable host and is
    /// dialed at loopback, so the fallback decides: a direct target gives the
    /// host of the endpoint as it is given, and a sidecar target gives the
    /// address of this process, never the loopback host of the endpoint.
    #[test]
    fn a_direct_target_gives_the_host_of_the_endpoint_and_a_sidecar_target_the_local_address() {
        let bootstrap_host = |host: HostKind| {
            let target = EngineTarget::new("127.0.0.1:30001", host, WorkerConfig::default());
            let endpoint = GrpcEndpoint::parse(target.url(), "--engine-url").unwrap();
            let prefill = discovery(|reported| {
                reported.server.disaggregation_mode = "prefill".into();
                reported.server.host = "0.0.0.0".into();
                reported.deployment.disaggregation_bootstrap_port = Some(4100);
            });
            Bootstrap::from_discovered(
                SglangEngineOptions::new(endpoint),
                bootstrap_host_fallback(target.host),
                prefill,
            )
            .map(|bootstrap| bootstrap.bootstrap_host)
        };

        assert_eq!(
            bootstrap_host(HostKind::Direct).unwrap().as_deref(),
            Some("127.0.0.1")
        );

        // The address of this process is a fact of the machine of the test.
        let local = dynamo_runtime::utils::local_ip_for_advertise();
        let sidecar = bootstrap_host(HostKind::Sidecar);
        if is_routable_host(&local) {
            assert_eq!(sidecar.unwrap().as_deref(), Some(local.as_str()));
        } else {
            // A machine with no routable address: the sidecar rule refuses the
            // loopback host of the endpoint, which the direct rule gave.
            let error = sidecar.unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert!(
                error
                    .to_string()
                    .contains("could not derive a routable prefill bootstrap host"),
                "{error}"
            );
        }
    }

    #[test]
    fn loopback_only_discovery_requires_override() {
        let error = resolve_bootstrap_host_with_local(
            None,
            "http://localhost:30001",
            &hosts("", Some("0.0.0.0:20000")),
            "127.0.0.1",
        )
        .unwrap_err();
        let message = error.to_string();
        // The option field for a typed caller, and the flag for the sidecar's operator.
        assert!(message.contains("set `bootstrap_host`"), "{message}");
        assert!(message.contains("`--bootstrap-host`"), "{message}");
    }

    #[test]
    fn dcp_registers_logical_kv_block_size() {
        let config = build_description(
            &discovery(|reported| {
                reported.deployment.page_size = Some(64);
                reported.deployment.dcp_size = 8;
                reported.server.max_total_num_tokens = Some(1024);
            }),
            DisaggregationMode::Decode,
            None,
            None,
        )
        .unwrap();
        let registration = config.tokens.unwrap();

        assert_eq!(registration.kv_cache_block_size, Some(512));
        assert_eq!(registration.total_kv_blocks, Some(16));
    }

    #[test]
    fn publishes_hicache_capacity() {
        let config = build_description(
            &discovery(|reported| {
                reported.deployment.enable_hierarchical_cache = true;
                reported.deployment.hicache_size = 0;
                reported.deployment.hicache_ratio = Some(3.0);
                reported.deployment.hicache_write_policy = Some("write_through".into());
                reported.deployment.page_size = Some(16);
                reported.server.max_total_num_tokens = Some(100);
            }),
            DisaggregationMode::Decode,
            None,
            None,
        )
        .unwrap();

        assert_eq!(
            config.runtime_data.get("native_offloading_capacity"),
            Some(&json!({"total_tokens": 204}))
        );
    }

    #[test]
    fn supports_deepseek_v4_hicache_capacity() {
        let capacity = |architecture: &str, host_total_tokens: Option<u64>| {
            build_description(
                &discovery(|reported| {
                    reported.model.architectures = vec![architecture.to_string()];
                    reported.deployment.enable_hierarchical_cache = true;
                    reported.deployment.hicache_size = 0;
                    reported.deployment.hicache_ratio = Some(2.0);
                    reported.deployment.hicache_write_policy = Some("write_back".into());
                    reported.deployment.hicache_host_total_tokens = host_total_tokens;
                    reported.deployment.page_size = Some(256);
                    reported.server.max_total_num_tokens = Some(8192);
                }),
                DisaggregationMode::Decode,
                None,
                None,
            )
            .unwrap()
            .runtime_data
            .remove("native_offloading_capacity")
        };
        for architecture in [
            "DeepseekV4ForCausalLM",
            "DeepseekV4ForCausalLMNextN",
            "DeepseekV4ForCausalLMDSpark",
        ] {
            assert_eq!(
                capacity(architecture, None),
                Some(json!({"total_tokens": 16384})),
                "{architecture}"
            );
        }
        assert_eq!(
            capacity("DeepseekV4ForCausalLM", Some(16640)),
            Some(json!({"total_tokens": 16640}))
        );
    }
}
