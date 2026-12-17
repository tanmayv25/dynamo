// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The direct host: a frontend that dials each engine itself, with no process beside the engine.
//!
//! The operator lists the engines. For each address the host keeps one connection of the
//! engine plugin, in a loop:
//!
//! | Step | What the host does |
//! |---|---|
//! | Connect | `connect` of the plugin, with a limit of 30 s. A shutdown cancels it |
//! | Check | The accept checks ([`crate::host::accept`]). A connection that the host rejects is closed |
//! | Register | The call wrapper of the entry in [`DirectDispatch`], then its endpoint record and its model card in discovery, then one capability report for each entry |
//! | Serve | The host follows the readiness of the entry and the loss of the connection |
//! | Hold | While the entry is not ready, its endpoint record is out of discovery: routers place no new request on it. The model card and the dispatch entry stay, so the open calls continue |
//! | Loss | The records and the dispatch entry go. The open calls end with an engine-shutdown error. `close` runs one time, with a limit of 10 s |
//! | Wait | 1 s, then double for each wait, 30 s at most, and 1 s again after a connection registers. 30 s after a configuration error or a rejected connection. Then the host connects again |
//! | Host stop | The entry serves for the drain window of the HTTP service. Then the host does the steps of a loss, and no `connect` |
//!
//! The records are in the discovery of this process. The endpoint record is a
//! `TransportType::Direct` worker under the instance id of the engine, so model watching,
//! routing and prefill activation run unchanged. The instance id is a hash of the address: it
//! is the same after each `connect`, and in each frontend that lists the engine.
//! [`DirectDispatch`] is the direct dispatch of the runtime: a router hands each request for
//! those workers to it, and it calls the call wrapper of the entry in this process.
//!
//! The host serves one entry with the tokens payload for each engine. An entry with the
//! frames payload or the JSON payload is off, and its capability report has the reason.
//!
//! KV events: the host writes the ZMQ publishers of the entry into its model card, and the
//! router of the frontend subscribes to them. The host has no publisher for KV events that a
//! plugin pushes, so it rejects a connection with such a source while KV routing is on.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::local_model::model_card_instance;
use dynamo_model_card::local_model::runtime_config::{
    DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY, DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY,
};
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::component::{Instance, TransportType};
use dynamo_runtime::discovery::DiscoveryInstance;
use dynamo_runtime::pipeline::network::StreamPrologueError;
use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;
use dynamo_runtime::pipeline::{
    AddressedRequest, AsyncEngine, AsyncEngineContextProvider, Context, Error, ManyIn, ManyOut,
    ResponseStream, SingleIn, StreamingDispatch,
};
use dynamo_runtime::protocols::annotated::Annotated;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::Instrument;

use crate::adapter::EngineAdapter;
use crate::connection::{
    EngineParameters, EnginePlugin, EngineTarget, Entry, EntryServing, HostKind, ReleaseRule,
};
use crate::engine::KvEventSource;
use crate::error::{BackendError, DynamoError, ErrorType, invalid_argument};
use crate::host::NOT_BUILT;
use crate::host::accept::{Accepted, accept, accept_plugin, is_configuration_error};
use crate::host::hosted::{HostedConnection, connect_with_limit};
use crate::host::limits::{Backoff, CONNECT_LIMIT, REJECTED_WAIT};
use crate::host::report::CapabilityReport;
use crate::worker::{
    WorkerConfig, build_local_model, resolve_model_type, resolve_worker_type_and_needs,
};

/// The wait before the host calls discovery again, after a call that puts the endpoint record
/// of an entry into discovery, or takes it out, failed.
const PLACEMENT_RETRY_INTERVAL: Duration = Duration::from_secs(1);

/// One engine the frontend dials, as the operator listed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectEngineSpec {
    /// Address of the engine's native API, which also identifies the engine.
    pub url: String,
}

/// Frontend settings the host applies to every entry it serves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirectEngineOptions {
    /// The namespace the engines register in. The frontend's model filter
    /// must admit it.
    pub namespace: String,
    /// The frontend's `--model-path`: the model's files on the frontend host,
    /// for an engine that reports a path that does not exist there.
    pub model_path: Option<String>,
}

impl DirectEngineOptions {
    /// Set these on the worker settings of an entry, as its plugin gave them. The
    /// namespace replaces the plugin's, so the frontend's model
    /// filter admits the engine.
    ///
    /// The model path acts as `--model-path` does for discovered workers: the
    /// path the engine reports is preferred, and the frontend's is used when
    /// that one does not exist on this host.
    pub fn apply(&self, config: &mut WorkerConfig) {
        config.namespace = self.namespace.clone();
        if let Some(model_path) = &self.model_path
            && !std::path::Path::new(&config.model_name).exists()
        {
            config.model_name = model_path.clone();
        }
    }
}

/// The routers' final hop in direct mode: the call wrapper of the engine each
/// request was routed to.
#[derive(Default)]
pub struct DirectDispatch {
    adapters: parking_lot::RwLock<HashMap<u64, Arc<EngineAdapter>>>,
    /// One supervisor per engine. Nothing waits for them on shutdown: `close`
    /// of a connection releases only this process's client, not the engine,
    /// which runs elsewhere.
    supervisors: TaskTracker,
}

impl DirectDispatch {
    /// Resolves once runtime shutdown has drained, withdrawn and released
    /// every engine.
    #[cfg(any(test, feature = "testing"))]
    pub async fn stopped(&self) {
        self.supervisors.wait().await;
    }
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for DirectDispatch {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.transfer(());
        let establish_timeout = addressed.establish_timeout();
        let (request, _, instance) = addressed.into_parts();
        let instance_id = instance
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    "direct dispatch needs the routed instance",
                )
            })?
            .id();
        let adapter = self
            .adapters
            .read()
            .get(&instance_id)
            .cloned()
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    format!("engine {instance_id} is not serving"),
                )
            })?;
        // As on the request plane: the engine has this long to open its
        // response stream, and a failure before the stream reports the engine
        // down, so a retry does not pick it again.
        let engine_context = context.context();
        let setup = adapter.generate(Context::rejoin(request, context));
        let stream = match establish_timeout {
            Some(timeout) => tokio::time::timeout(timeout, setup).await.map_err(|_| {
                tracing::warn!(
                    request_id = engine_context.id(),
                    instance_id,
                    timeout_secs = timeout.as_secs_f64(),
                    "engine did not establish its response stream before the timeout"
                );
                error(
                    ErrorType::ResponseTimeout,
                    format!(
                        "engine {instance_id} did not establish its response stream within {timeout:?}"
                    ),
                )
            })?,
            None => setup.await,
        };
        match stream {
            Ok(stream) => Ok(stream),
            // The client went away, not the engine: end the stream, as the
            // request plane does, instead of reporting the engine down.
            Err(_) if engine_context.is_stopped() || engine_context.is_killed() => Ok(
                ResponseStream::new(Box::pin(futures::stream::empty()), engine_context),
            ),
            Err(setup_error) => {
                let engine_error: &(dyn std::error::Error + 'static) = setup_error.as_ref();
                Err(pre_stream_failure_error(StreamPrologueError::new(
                    setup_error.to_string(),
                    DynamoError::from(engine_error),
                ))
                .into())
            }
        }
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "engines dialed directly take unary requests only",
        )
        .into())
    }
}

/// Host every listed engine through connections of `plugin`, each in its own loop: connect to
/// it, register its entry, and keep the entry registered while the connection lives. Returns
/// once the loop of every engine runs, without waiting for any engine to serve; an engine
/// that is down is connected again after a wait, and the others serve meanwhile.
///
/// - `engine` is the engine type, for example `sglang`. The capability report names the
///   engine by it.
/// - `parameters` are the operator's settings for the engine type. The target of each
///   `connect` has them.
/// - `options` are the frontend's settings for every entry.
///
/// Fails, and calls no `connect`, on shared discovery, an empty list, an engine listed twice,
/// a plugin that does not list the direct host or that refuses the parameters, or a runtime
/// that already has a direct dispatch, which a second call on one runtime finds.
///
/// A connection that this frontend rejects (such as one with KV events it cannot subscribe
/// to), and a `connect` that fails with an invalid-argument error, are logged as errors. The
/// host connects again after 30 s: the operator must change something first.
///
/// Each entry's worker settings, and with them its role, come from the plugin on every
/// `connect`.
///
/// `drt` must use process-local discovery: the engines are listed by the
/// operator, not discovered, and their records name addresses only this
/// frontend can dial.
///
/// On runtime shutdown the engines keep serving for the HTTP service's drain
/// (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`), so the requests it has admitted
/// finish, and are released after it.
pub async fn serve_direct_engines(
    drt: &DistributedRuntime,
    specs: Vec<DirectEngineSpec>,
    plugin: Arc<dyn EnginePlugin>,
    engine: &str,
    parameters: EngineParameters,
    options: DirectEngineOptions,
) -> Result<Arc<DirectDispatch>, DynamoError> {
    let shutdown_drain = dynamo_runtime::config::http_graceful_shutdown_timeout();
    serve_engines(
        drt,
        specs,
        plugin,
        engine,
        parameters,
        options,
        shutdown_drain,
    )
    .await
}

/// [`serve_direct_engines`] with an explicit shutdown drain window, for cross-crate tests.
#[cfg(any(test, feature = "testing"))]
pub async fn serve_direct_engines_with_shutdown_drain(
    drt: &DistributedRuntime,
    specs: Vec<DirectEngineSpec>,
    plugin: Arc<dyn EnginePlugin>,
    engine: &str,
    parameters: EngineParameters,
    options: DirectEngineOptions,
    shutdown_drain: Duration,
) -> Result<Arc<DirectDispatch>, DynamoError> {
    serve_engines(
        drt,
        specs,
        plugin,
        engine,
        parameters,
        options,
        shutdown_drain,
    )
    .await
}

/// [`serve_direct_engines`] with the shutdown drain window given.
async fn serve_engines(
    drt: &DistributedRuntime,
    specs: Vec<DirectEngineSpec>,
    plugin: Arc<dyn EnginePlugin>,
    engine: &str,
    parameters: EngineParameters,
    options: DirectEngineOptions,
    shutdown_drain: Duration,
) -> Result<Arc<DirectDispatch>, DynamoError> {
    if !drt.discovery_is_process_local() {
        return Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "direct mode needs process-local discovery (--discovery-backend mem); \
             engines are listed, not discovered",
        ));
    }
    if specs.is_empty() {
        return Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "direct mode needs at least one engine",
        ));
    }
    let mut urls = HashSet::new();
    for spec in &specs {
        if !urls.insert(normalized_url(&spec.url)) {
            return Err(error(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!("engine {} is listed twice", spec.url),
            ));
        }
    }
    // The host makes no `connect` to a plugin that it refuses.
    accept_plugin(plugin.as_ref(), HostKind::Direct)?;
    plugin
        .validate(&parameters)
        .map_err(|refused| invalid_argument(format!("engine parameters: {refused}")))?;

    // Before any engine is published: routers check for this dispatch once,
    // when the first model card builds them.
    let dispatch = Arc::new(DirectDispatch::default());
    drt.register_direct_dispatch::<PreprocessedRequest, Annotated<LLMEngineOutput>>(
        dispatch.clone(),
    )
    .map_err(|register_error| {
        error(
            ErrorType::Backend(BackendError::InvalidArgument),
            format!("register the direct dispatch: {register_error}"),
        )
    })?;
    let shutdown = drt.primary_token();
    for spec in specs {
        let host = DirectEngineHost {
            drt: drt.clone(),
            plugin: plugin.clone(),
            engine: engine.to_string(),
            target: target(&spec.url, &parameters, &options),
            options: options.clone(),
            dispatch: dispatch.clone(),
            shutdown_drain,
        };
        dispatch
            .supervisors
            .spawn(host.supervise(shutdown.clone()).in_current_span());
    }
    dispatch.supervisors.close();
    Ok(dispatch)
}

/// Stable instance id for an engine, shared by every frontend that lists it.
pub fn instance_id_for_url(url: &str) -> u64 {
    dynamo_runtime::discovery::hash_pod_name(&normalized_url(url))
}

fn normalized_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

/// The target of each `connect` to the engine at `url`. The address is as the operator
/// listed it. The worker settings have the frontend's namespace. The target has no runtime
/// handle: a plugin makes no record of its own in the discovery of a frontend.
fn target(url: &str, parameters: &EngineParameters, options: &DirectEngineOptions) -> EngineTarget {
    let worker = WorkerConfig {
        namespace: options.namespace.clone(),
        ..WorkerConfig::default()
    };
    EngineTarget::new(url, HostKind::Direct, worker)
        .with_parameters(parameters.clone())
        .with_instance_id(instance_id_for_url(url))
        .with_connect_timeout(CONNECT_LIMIT)
}

/// One listed engine and everything needed to connect to it again.
struct DirectEngineHost {
    drt: DistributedRuntime,
    plugin: Arc<dyn EnginePlugin>,
    /// The engine type, for the capability report.
    engine: String,
    /// The target of each `connect`. Its instance id is also the key of the engine in the
    /// dispatch and the instance id of its records.
    target: EngineTarget,
    options: DirectEngineOptions,
    dispatch: Arc<DirectDispatch>,
    /// How long the engine keeps serving once runtime shutdown starts.
    shutdown_drain: Duration,
}

/// The entry of a connection that the host registered, and the records that publish it.
struct RegisteredEntry {
    /// The model card, in discovery from the registration to the withdrawal. `None` until
    /// the host registers it.
    card: Option<DiscoveryInstance>,
    /// The endpoint record. Routers place new requests on the entry while it is in
    /// discovery.
    endpoint: DiscoveryInstance,
    /// Whether the endpoint record is in discovery. `None` after a call of discovery that
    /// failed: the host does not know.
    placed: Option<bool>,
    /// The readiness signal of the entry. An entry with none is always ready.
    readiness: Option<watch::Receiver<bool>>,
}

impl RegisteredEntry {
    /// The live value of the readiness signal. After the plugin drops its sender, the last
    /// value stays.
    fn is_ready(&mut self) -> bool {
        self.readiness
            .as_mut()
            .is_none_or(|signal| *signal.borrow_and_update())
    }
}

/// Resolves when the readiness signal has a new value: `true`. Resolves with `false` when
/// the plugin dropped its sender, so no value can follow. Never resolves for an entry with no
/// signal.
async fn readiness_changed(readiness: &mut Option<watch::Receiver<bool>>) -> bool {
    match readiness {
        Some(signal) => signal.changed().await.is_ok(),
        None => std::future::pending().await,
    }
}

impl DirectEngineHost {
    fn url(&self) -> &str {
        self.target.url()
    }

    /// The loop of the host for one engine: connect, register the entry, serve until the
    /// connection is lost, withdraw the entry, close the connection, wait, and connect again.
    /// Returns when `shutdown` is cancelled: at once from a `connect` or a wait, and after the
    /// drain window from a connection that serves.
    async fn supervise(self, shutdown: CancellationToken) {
        let url = self.url();
        let mut backoff = Backoff::new();
        loop {
            let connected = tokio::select! {
                biased;
                // The `connect` is dropped. There is no connection, so no `close`.
                _ = shutdown.cancelled() => return,
                connected = connect_with_limit(self.plugin.as_ref(), &self.target) => connected,
            };
            let wait = match connected {
                Ok(connection) => {
                    let connection = HostedConnection::new(connection);
                    match self.register(&connection).await {
                        Ok(mut entry) => {
                            backoff.reset();
                            let stopped = self.serve(&connection, &mut entry, &shutdown).await;
                            self.withdraw(entry).await;
                            // Fires the calls token, which ends each open call, and then
                            // calls `close` of the plugin.
                            connection.close().await;
                            if stopped {
                                return;
                            }
                            backoff.next_wait()
                        }
                        Err(rejected) if is_configuration_error(&rejected) => {
                            tracing::error!(
                                %url,
                                reason = %rejected.message(),
                                retry_in = ?REJECTED_WAIT,
                                "the direct host rejects the engine connection"
                            );
                            connection.close().await;
                            REJECTED_WAIT
                        }
                        Err(register_error) => {
                            let wait = backoff.next_wait();
                            tracing::warn!(
                                %url,
                                %register_error,
                                retry_in = ?wait,
                                "engine serves but could not be registered"
                            );
                            connection.close().await;
                            wait
                        }
                    }
                }
                Err(connect_error) if is_configuration_error(&connect_error) => {
                    tracing::error!(
                        %url,
                        %connect_error,
                        retry_in = ?REJECTED_WAIT,
                        "engine connect failed with a configuration error"
                    );
                    REJECTED_WAIT
                }
                Err(connect_error) => {
                    let wait = backoff.next_wait();
                    tracing::warn!(
                        %url,
                        %connect_error,
                        retry_in = ?wait,
                        "engine is not serving yet"
                    );
                    wait
                }
            };
            tokio::select! {
                _ = shutdown.cancelled() => return,
                _ = tokio::time::sleep(wait) => {}
            }
        }
    }

    /// Check the connection, make its entry dispatchable, then publish it: the endpoint
    /// record if the entry is ready, and the model card. An error leaves nothing registered;
    /// the caller closes the connection.
    async fn register(
        &self,
        connection: &HostedConnection,
    ) -> Result<RegisteredEntry, DynamoError> {
        let url = self.url();
        let instance_id = self.target.instance_id;
        let accepted = accept(HostKind::Direct, connection.entries())?;
        let reports = CapabilityReport::for_connection(&self.engine, &self.target, &accepted);
        // An entry is taken apart before the first await: this future goes to another
        // thread, and a reference to an entry cannot.
        let Accepted { served, off } = accepted;
        drop(off);
        let Entry {
            mut description,
            serving,
            readiness,
            kv_events,
            ..
        } = served;
        let EntryServing::Tokens(serving) = serving else {
            return Err(invalid_argument(format!(
                "the direct host serves the tokens payload; the payload of entry '{}' is {NOT_BUILT}",
                description.endpoint_name()
            )));
        };

        self.options.apply(&mut description.worker);
        if description.worker.model_name.is_empty() {
            description.worker.model_name = description.model.clone();
        }
        let model_type = resolve_model_type(&description.worker)?;
        let (worker_type, needs) = resolve_worker_type_and_needs(&description.worker);
        // With KV routing off the router subscribes to no publisher, so the host does not
        // read the sources of the entry.
        if description.worker.enable_kv_routing {
            record_kv_event_sources(&mut description.runtime_data, kv_events, url)?;
        }
        let mut card = build_local_model(&description).await?.into_card();
        card.model_type = model_type;
        card.model_input = description.worker.model_input;
        card.worker_type = Some(worker_type);
        card.needs = needs;

        let role = description.role();
        let worker = &description.worker;
        let component = role.registration_component(&worker.component).to_string();
        let endpoint = DiscoveryInstance::Endpoint(Instance {
            namespace: worker.namespace.clone(),
            component: component.clone(),
            endpoint: worker.endpoint.clone(),
            instance_id,
            transport: TransportType::Direct(url.to_string()),
            device_type: None,
            request_plane_codec: None,
        });
        let model = model_card_instance(
            worker.namespace.clone(),
            component,
            worker.endpoint.clone(),
            &card,
            instance_id,
        )
        .map_err(|card_error| {
            error(
                ErrorType::Backend(BackendError::Unknown),
                format!("model card: {card_error}"),
            )
        })?;

        // The call wrapper ends each open call of the entry when the calls token of the
        // connection fires.
        let adapter = EngineAdapter::new(serving, role)
            .with_release_requests(description.release == ReleaseRule::EncoderResult)
            .with_calls_token(connection.calls_token());
        self.dispatch
            .adapters
            .write()
            .insert(instance_id, Arc::new(adapter));
        let mut entry = RegisteredEntry {
            card: None,
            endpoint,
            placed: Some(false),
            readiness,
        };
        // The endpoint first, so routers built when the model card appears
        // already see the instance. An entry that is not ready has its card only.
        let ready = entry.is_ready();
        let registered = async {
            if ready {
                let discovery = self.drt.discovery();
                discovery.register_instance(entry.endpoint.clone()).await?;
                entry.placed = Some(true);
            }
            entry.card = Some(self.drt.discovery().register_instance(model).await?);
            anyhow::Ok(())
        }
        .await;
        if let Err(register_error) = registered {
            self.withdraw(entry).await;
            return Err(error(
                ErrorType::Backend(BackendError::Unknown),
                format!("register engine {url}: {register_error}"),
            ));
        }
        tracing::info!(
            %url,
            instance_id,
            mode = ?role,
            ready,
            "serving engine directly"
        );
        for report in reports {
            report.log();
        }
        Ok(entry)
    }

    /// Keep the placement of the entry true to its readiness, until the connection is lost
    /// or the host stops. True if the host stopped: the entry then served for the drain
    /// window first.
    async fn serve(
        &self,
        connection: &HostedConnection,
        entry: &mut RegisteredEntry,
        shutdown: &CancellationToken,
    ) -> bool {
        // One `lost` future for the connection.
        let mut lost = std::pin::pin!(connection.lost());
        // False once the plugin dropped the sender of the readiness signal.
        let mut follows = entry.readiness.is_some();
        loop {
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => {
                    // The same token starts the HTTP service's drain. The requests
                    // it has admitted, in flight here or still to be routed, need
                    // the engine until that drain ends; `close` would fail them
                    // with no engine left to migrate to.
                    tokio::select! {
                        _ = tokio::time::sleep(self.shutdown_drain) => {}
                        _ = &mut lost => {}
                    }
                    return true;
                }
                reason = &mut lost => {
                    tracing::warn!(
                        url = %self.url(),
                        %reason,
                        "engine stopped serving; removed it from routing"
                    );
                    return false;
                }
                changed = readiness_changed(&mut entry.readiness), if follows => {
                    if !changed {
                        follows = false;
                        continue;
                    }
                }
                _ = tokio::time::sleep(PLACEMENT_RETRY_INTERVAL), if entry.placed.is_none() => {}
            }
            self.place(entry).await;
        }
    }

    /// Make discovery true to the readiness of the entry: its endpoint record is in
    /// discovery while the entry is ready. A call of discovery that fails leaves the
    /// placement unknown, and [`serve`](Self::serve) calls this again after
    /// [`PLACEMENT_RETRY_INTERVAL`].
    async fn place(&self, entry: &mut RegisteredEntry) {
        let ready = entry.is_ready();
        if entry.placed == Some(ready) {
            return;
        }
        let discovery = self.drt.discovery();
        let result = if ready {
            discovery
                .register_instance(entry.endpoint.clone())
                .await
                .map(drop)
        } else {
            discovery.unregister(entry.endpoint.clone()).await
        };
        match result {
            Ok(()) => {
                entry.placed = Some(ready);
                if ready {
                    tracing::info!(url = %self.url(), "engine is ready; routers place requests on it");
                } else {
                    tracing::info!(
                        url = %self.url(),
                        "engine is not ready; removed it from placement, its open requests continue"
                    );
                }
            }
            Err(placement_error) => {
                entry.placed = None;
                tracing::warn!(
                    url = %self.url(),
                    ready,
                    %placement_error,
                    "engine placement could not be changed; trying again"
                );
            }
        }
    }

    /// Withdraw the entry from discovery and from the dispatch: the model card, the
    /// endpoint record, then the call wrapper. A request that a router sends after this
    /// finds no engine here.
    async fn withdraw(&self, entry: RegisteredEntry) {
        let discovery = self.drt.discovery();
        // Also when the placement is unknown: the record can be in discovery.
        let endpoint = (entry.placed != Some(false)).then_some(entry.endpoint);
        for record in entry.card.into_iter().chain(endpoint) {
            if let Err(unregister_error) = discovery.unregister(record).await {
                tracing::warn!(url = %self.url(), %unregister_error, "engine unregistration failed");
            }
        }
        self.dispatch
            .adapters
            .write()
            .remove(&self.target.instance_id);
    }
}

/// Name the engine's ZMQ KV-event publishers in its runtime data, by rank, so
/// the frontend subscribes to them itself.
///
/// The endpoint, the rank and `idempotent_stores` reach the router's ZMQ
/// ingress; stores are idempotent there only when every publisher of the
/// engine says so. Unlike the sidecar's subscriber, that ingress:
/// - subscribes to every topic on the socket, not only `topic`;
/// - does not rewrite multimodal events with `image_token_id`, so KV routing
///   of requests with images is not exact, as when the engine sets none;
/// - does not watch `heartbeat_timeout`: a publisher that goes quiet keeps
///   its blocks in the index until the engine is lost.
///
/// `engine_url` is where this frontend dials the engine; see
/// [`kv_events_endpoint`].
fn record_kv_event_sources(
    runtime_data: &mut HashMap<String, serde_json::Value>,
    sources: Vec<KvEventSource>,
    engine_url: &str,
) -> Result<(), DynamoError> {
    let mut endpoints = serde_json::Map::new();
    let mut idempotent_stores = true;
    for source in sources {
        match source {
            KvEventSource::Zmq {
                endpoint,
                dp_rank,
                idempotent_stores: idempotent,
                topic: _,
                image_token_id: _,
                heartbeat_timeout: _,
            } => {
                endpoints.insert(
                    dp_rank.to_string(),
                    kv_events_endpoint(endpoint, engine_url).into(),
                );
                idempotent_stores &= idempotent;
            }
            KvEventSource::Push { dp_rank, .. } => {
                return Err(error(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    format!(
                        "DP rank {dp_rank} pushes KV events in-process; a frontend can only subscribe to ZMQ publishers"
                    ),
                ));
            }
        }
    }
    if endpoints.is_empty() {
        return Ok(());
    }
    runtime_data.insert(
        DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY.to_string(),
        endpoints.into(),
    );
    if idempotent_stores {
        runtime_data.insert(
            DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY.to_string(),
            true.into(),
        );
    }
    Ok(())
}

/// The address this frontend subscribes to a KV-event publisher at. A
/// loopback address an engine reports is on the engine's own host, where its
/// sidecar runs. A frontend that dials the engine at another host subscribes
/// at that host instead.
///
/// This is a workaround until engines report the host a publisher is bound
/// to. SGLang reports loopback both for a publisher bound on every interface,
/// which the rewritten address reaches, and for one bound on loopback only,
/// which nothing off the engine's host can reach.
fn kv_events_endpoint(endpoint: String, engine_url: &str) -> String {
    let Some(engine_host) = engine_host(engine_url) else {
        return endpoint;
    };
    let publisher = endpoint.strip_prefix("tcp://").and_then(split_host_port);
    match publisher {
        Some((host, port)) if is_loopback_host(host) && !dials_this_host(engine_host) => {
            format!("tcp://{engine_host}:{port}")
        }
        _ => endpoint,
    }
}

/// The host an engine is dialed at, with an IPv6 host in its brackets. `None`
/// for a Unix socket, which is on this host. The URL may have no scheme, and
/// no port: the port is dropped from an address that names the default one.
fn engine_host(engine_url: &str) -> Option<&str> {
    let engine_url = engine_url.trim();
    if engine_url.starts_with("unix:") {
        return None;
    }
    let authority = engine_url
        .split_once("://")
        .map_or(engine_url, |(_, authority)| authority);
    let authority = authority.split('/').next().unwrap_or_default();
    let host = split_host_port(authority).map_or(authority, |(host, _)| host);
    (!host.is_empty()).then_some(host)
}

/// `HOST` and `PORT` of `HOST:PORT`, with an IPv6 host in its brackets.
fn split_host_port(authority: &str) -> Option<(&str, &str)> {
    let (host, port) = authority.rsplit_once(':')?;
    let bracketed = host.starts_with('[') && host.ends_with(']');
    (!host.is_empty() && !port.is_empty() && (bracketed || !host.contains(':')))
        .then_some((host, port))
}

fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_matches(&['[', ']'][..]);
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

/// Whether an engine dialed at `host` is on this host: at a loopback address,
/// or at the unspecified one, which connects to this host.
fn dials_this_host(host: &str) -> bool {
    is_loopback_host(host)
        || host
            .trim_matches(&['[', ']'][..])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_unspecified())
}

fn error(error_type: ErrorType, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_model_card::model_type::ModelInput;
    use dynamo_runtime::Runtime;
    use dynamo_runtime::discovery::DiscoveryQuery;
    use dynamo_runtime::distributed::DistributedConfig;
    use futures::StreamExt;
    use tokio::time::Instant;

    use super::*;
    use crate::connection::{EngineConnection, EngineProviderError, Shapes, TokenDescription};
    use crate::disagg::DisaggregationMode;
    use crate::error::{cannot_connect, engine_shutdown};
    use crate::host::accept::{
        MORE_THAN_ONE_ENTRY, NO_ENTRIES, PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST,
    };
    use crate::host::limits::{CLOSE_LIMIT, CONNECT_TIMER_MARGIN, FIRST_WAIT};
    use crate::testing::{FakeEntry, FakePlugin, tokens_serving};

    const MODEL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
    );
    const A: &str = "http://127.0.0.1:30001";
    /// The engine type of the tests. The capability report names the engine by it.
    const ENGINE: &str = "fake";
    /// Tokens per KV block, as the engines report it.
    const BLOCK_SIZE: u32 = 16;
    /// How long a test waits for the host, on the clock of tokio. It is longer than the waits
    /// of the host that a test with a paused clock passes.
    const TEST_LIMIT: Duration = Duration::from_secs(300);

    /// The entry of the engine of a test: the model of the tests, and the facts that an
    /// engine reports for it.
    fn entry() -> FakeEntry {
        FakeEntry::tokens().describe(|description| {
            description.model = MODEL.to_string();
            description.served_model_name = Some("direct-test-model".to_string());
            description.tokens = Some(TokenDescription {
                kv_cache_block_size: Some(BLOCK_SIZE),
                context_length: Some(4096),
                ..TokenDescription::default()
            });
        })
    }

    /// An engine that is up. Its connection has the one entry of [`entry`].
    fn engine() -> FakePlugin {
        FakePlugin::new().with_entries([entry()])
    }

    /// The frontend's settings in the tests: the namespace that the queries of the tests read.
    fn options() -> DirectEngineOptions {
        DirectEngineOptions {
            namespace: WorkerConfig::default().namespace,
            model_path: None,
        }
    }

    fn specs(urls: &[&str]) -> Vec<DirectEngineSpec> {
        urls.iter()
            .map(|url| DirectEngineSpec {
                url: url.to_string(),
            })
            .collect()
    }

    async fn runtime() -> DistributedRuntime {
        DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap()
    }

    /// Host the engine of `fake` at `url`.
    async fn host_at(
        drt: &DistributedRuntime,
        fake: &FakePlugin,
        url: &str,
    ) -> Arc<DirectDispatch> {
        serve_direct_engines(
            drt,
            specs(&[url]),
            Arc::new(fake.clone()),
            ENGINE,
            EngineParameters::empty(),
            options(),
        )
        .await
        .unwrap()
    }

    /// Host the engine of `fake` at [`A`].
    async fn host(drt: &DistributedRuntime, fake: &FakePlugin) -> Arc<DirectDispatch> {
        host_at(drt, fake, A).await
    }

    /// The error of a start of the host that fails.
    fn start_error(result: Result<Arc<DirectDispatch>, DynamoError>) -> DynamoError {
        match result {
            Ok(_) => panic!("the host must not start"),
            Err(refused) => refused,
        }
    }

    /// The endpoint records of the engines in the discovery of `drt`: the placement of their
    /// entries.
    async fn endpoint_records(drt: &DistributedRuntime) -> Vec<Instance> {
        let worker = WorkerConfig::default();
        let query = DiscoveryQuery::Endpoint {
            namespace: worker.namespace,
            component: worker.component,
            endpoint: worker.endpoint,
        };
        let records = drt.discovery().list(query).await.unwrap();
        records
            .into_iter()
            .filter_map(|record| match record {
                DiscoveryInstance::Endpoint(instance) => Some(instance),
                _ => None,
            })
            .collect()
    }

    /// The model cards in the discovery of `drt`.
    async fn cards(drt: &DistributedRuntime) -> Vec<ModelDeploymentCard> {
        let records = drt.discovery().list(DiscoveryQuery::AllModels).await;
        records
            .unwrap()
            .iter()
            .map(|card| card.deserialize_model::<ModelDeploymentCard>().unwrap())
            .collect()
    }

    /// Wait until `condition` holds. The sleep is short, so that a test with a paused clock
    /// does not pass a wait of the host.
    async fn until(what: &str, condition: impl Fn() -> bool) {
        tokio::time::timeout(TEST_LIMIT, async {
            while !condition() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
    }

    /// Wait until the discovery of `drt` has `count` endpoint records of the engines.
    async fn until_placed(drt: &DistributedRuntime, count: usize) {
        tokio::time::timeout(TEST_LIMIT, async {
            while endpoint_records(drt).await.len() != count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {count} endpoint records"));
    }

    /// Wait until the discovery of `drt` has `count` model cards.
    async fn until_cards(drt: &DistributedRuntime, count: usize) {
        tokio::time::timeout(TEST_LIMIT, async {
            while cards(drt).await.len() != count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {count} model cards"));
    }

    /// A request that a router addressed to the engine at [`A`].
    fn routed_request() -> AddressedRequest<PreprocessedRequest> {
        let request = PreprocessedRequest::builder()
            .model("direct-test-model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let instance = Instance {
            namespace: "direct-dispatch".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            instance_id: instance_id_for_url(A),
            transport: TransportType::Direct(A.to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        AddressedRequest::for_instance(request, instance)
    }

    /// A dispatch that hosts the engine of `fake`, and a request routed to that engine.
    async fn dispatch_to(
        fake: &FakePlugin,
    ) -> (DirectDispatch, AddressedRequest<PreprocessedRequest>) {
        let target = EngineTarget::new(A, HostKind::Direct, WorkerConfig::default());
        let connection = fake.connect(&target).await.expect("the fake engine is up");
        let entry = connection.entries().pop().expect("one tokens entry");
        let dispatch = DirectDispatch::default();
        dispatch.adapters.write().insert(
            instance_id_for_url(A),
            Arc::new(EngineAdapter::new(
                tokens_serving(&entry),
                DisaggregationMode::Aggregated,
            )),
        );
        (dispatch, routed_request())
    }

    /// Send one request to the engine at [`A`] through `dispatch`, and give the items of its
    /// stream. The call must end.
    async fn call(dispatch: &DirectDispatch) -> Vec<Annotated<LLMEngineOutput>> {
        let stream = dispatch
            .generate(Context::new(routed_request()))
            .await
            .expect("the engine takes the request");
        tokio::time::timeout(Duration::from_secs(5), stream.collect())
            .await
            .expect("the call did not end")
    }

    /// The class of the error of a request that the dispatch did not give to an engine.
    async fn refused_call(dispatch: &DirectDispatch) -> Option<ErrorType> {
        let Err(refused) = dispatch.generate(Context::new(routed_request())).await else {
            panic!("no engine serves the request");
        };
        refused
            .downcast_ref::<DynamoError>()
            .map(DynamoError::error_type)
    }

    /// The log of the thread of the test, at the level info and above, until it is dropped.
    /// A test with the default runtime runs the tasks of the host on that thread.
    struct CapturedLog {
        bytes: Arc<parking_lot::Mutex<Vec<u8>>>,
        _subscriber: tracing::subscriber::DefaultGuard,
        _interest: tracing::Dispatch,
    }

    impl CapturedLog {
        fn text(&self) -> String {
            String::from_utf8(self.bytes.lock().clone()).unwrap()
        }

        /// The lines of the log that have `text`.
        fn lines_with(&self, text: &str) -> Vec<String> {
            self.text()
                .lines()
                .filter(|line| line.contains(text))
                .map(str::to_string)
                .collect()
        }
    }

    fn capture_log() -> CapturedLog {
        // A second dispatcher makes tracing ask each one if it wants an event. With one
        // dispatcher, a test of a different thread can turn the event of this test off.
        static IDLE_DISPATCHER: OnceLock<tracing::Dispatch> = OnceLock::new();
        IDLE_DISPATCHER
            .get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));

        #[derive(Clone)]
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

        let bytes = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let writer = Captured(bytes.clone());
        let interest = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .finish();
        CapturedLog {
            bytes,
            _subscriber: tracing::subscriber::set_default(subscriber),
            _interest: interest,
        }
    }

    /// Host an engine whose connection has `entries`, until the host closes that connection.
    /// The host must register nothing. Gives the reason that the host logged.
    async fn rejection(entries: impl IntoIterator<Item = FakeEntry>) -> String {
        let drt = runtime().await;
        let fake = FakePlugin::new().with_entries(entries);
        let log = capture_log();
        let dispatch = host(&drt, &fake).await;
        until("the host closes the connection", || fake.closes() >= 1).await;

        assert_eq!(fake.order(), ["connect", "close"]);
        assert!(endpoint_records(&drt).await.is_empty());
        assert!(cards(&drt).await.is_empty());
        assert!(dispatch.adapters.read().is_empty());
        drt.shutdown();
        tokio::time::timeout(TEST_LIMIT, dispatch.stopped())
            .await
            .expect("a shutdown ends the wait of the host");

        let rejections = log.lines_with("the direct host rejects the engine connection");
        assert_eq!(rejections.len(), 1, "{}", log.text());
        let line = &rejections[0];
        assert!(line.contains("ERROR"), "{line}");
        assert!(line.contains(&format!("url={A}")), "{line}");
        assert!(line.contains("retry_in=30s"), "{line}");
        let reason = line.split_once("reason=").expect("the reason").1;
        reason
            .split_once(" retry_in=")
            .expect("the wait")
            .0
            .to_string()
    }

    // The engine connects and registers, and its connection is lost at once. A connection
    // that registers sets the wait to 1 s, so the host connects again 1 s after each loss.
    // A `connect` that fails makes the next wait two times as long.
    #[tokio::test(start_paused = true)]
    async fn a_connection_that_registers_sets_the_wait_to_one_second() {
        let drt = runtime().await;
        let fake = engine();
        fake.lose_new_connections(Some(engine_shutdown("engine stopped")));
        host(&drt, &fake).await;

        until("the engine connects four times", || fake.connects() >= 4).await;
        let returns = fake.connects();
        let times = fake.connect_times();
        for pair in times.windows(2) {
            let wait = pair[1] - pair[0];
            assert!(
                wait >= FIRST_WAIT && wait < FIRST_WAIT * 2,
                "each return comes after the first wait: {wait:?}"
            );
        }

        // The engine goes down. Its last connection registered, so the wait after that
        // loss is the first wait, and each `connect` that fails doubles it.
        fake.set_up(false);
        until("three connects fail", || fake.connects() >= returns + 3).await;
        let times = fake.connect_times();
        let last_return = times[returns] - times[returns - 1];
        assert!(
            last_return >= FIRST_WAIT && last_return < FIRST_WAIT * 2,
            "{last_return:?}"
        );
        assert_eq!(times[returns + 1] - times[returns], FIRST_WAIT * 2);
        assert_eq!(times[returns + 2] - times[returns + 1], FIRST_WAIT * 4);
        assert_eq!(
            fake.closes(),
            returns,
            "one `close` for each connection that was lost"
        );
        drt.shutdown();
    }

    // The engine is down. The waits between the `connect` calls are 1 s, then double, and 30 s
    // at most. After a connection registers, the wait starts at 1 s again.
    #[tokio::test(start_paused = true)]
    async fn the_wait_doubles_to_thirty_seconds_and_starts_again_when_a_connection_registers() {
        let drt = runtime().await;
        let fake = engine();
        fake.set_up(false);
        host(&drt, &fake).await;

        until("eight connects fail", || fake.connects() >= 8).await;
        let times = fake.connect_times();
        let waits: Vec<Duration> = times[..8]
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        assert_eq!(waits, [1, 2, 4, 8, 16, 30, 30].map(Duration::from_secs));
        assert_eq!(
            fake.closes(),
            0,
            "a `connect` that fails gives nothing to close"
        );

        fake.set_up(true);
        until_placed(&drt, 1).await;
        let registered = fake.connects();
        assert_eq!(registered, 9);

        // The engine goes down and its connection is lost.
        fake.set_up(false);
        let lost_at = Instant::now();
        fake.lose(engine_shutdown("engine stopped"));
        until("three more connects fail", || {
            fake.connects() >= registered + 3
        })
        .await;
        let times = fake.connect_times();
        let first = times[registered] - lost_at;
        assert!(first >= FIRST_WAIT && first < FIRST_WAIT * 2, "{first:?}");
        assert_eq!(times[registered + 1] - times[registered], FIRST_WAIT * 2);
        assert_eq!(
            times[registered + 2] - times[registered + 1],
            FIRST_WAIT * 4
        );
        drt.shutdown();
    }

    // `A` connects, but its plugin pushes KV events, which a frontend cannot subscribe to.
    // The host rejects the connection: it closes it one time, registers nothing, and connects
    // again after 30 s.
    #[tokio::test(start_paused = true)]
    async fn a_rejected_connection_is_closed_and_connected_again_after_thirty_seconds() {
        let drt = runtime().await;
        let fake = FakePlugin::new().with_entries([entry().with_pushed_kv_events(0)]);
        let dispatch = host(&drt, &fake).await;

        until("the host connects again", || fake.connects() >= 2).await;
        assert_eq!(fake.order()[..3], ["connect", "close", "connect"]);
        let times = fake.connect_times();
        assert_eq!(times[1] - times[0], REJECTED_WAIT);
        assert_eq!(REJECTED_WAIT, Duration::from_secs(30));
        assert!(endpoint_records(&drt).await.is_empty());
        assert!(cards(&drt).await.is_empty());
        assert!(dispatch.adapters.read().is_empty());
        assert_eq!(fake.pushed_publishers(), 0);
        drt.shutdown();
    }

    // `A` has a KV event source that a frontend cannot subscribe to, which a frontend that
    // routes by KV events rejects. With KV routing off the host does not read the sources:
    // the engine serves, and the report says that the KV events are off.
    #[tokio::test]
    async fn kv_event_sources_are_ignored_with_kv_routing_off() {
        let drt = runtime().await;
        let fake = FakePlugin::new().with_entries([entry()
            .with_pushed_kv_events(0)
            .describe(|description| description.worker.enable_kv_routing = false)]);
        let log = capture_log();
        host(&drt, &fake).await;

        until_placed(&drt, 1).await;
        let card = cards(&drt).await.remove(0);
        assert!(
            !card
                .runtime_config
                .runtime_data
                .contains_key(DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY)
        );
        assert_eq!(fake.pushed_publishers(), 0);
        let reports = log.lines_with("capability report");
        assert_eq!(reports.len(), 1, "{}", log.text());
        assert!(
            reports[0].contains(r#""kv_events_pushed":"off: KV routing is off""#),
            "{}",
            reports[0]
        );
        drt.shutdown();
    }

    // A `connect` fails while the engine is down, or while it reports a setting that its
    // plugin does not take. A restart of the engine changes either, so the host connects
    // again: after the first wait for an engine that is down, and after 30 s for a
    // configuration error.
    #[tokio::test(start_paused = true)]
    async fn an_engine_that_cannot_connect_yet_is_connected_again() {
        let drt = runtime().await;
        let fake = engine();
        fake.fail_next_connects([
            cannot_connect("engine is not up"),
            invalid_argument("engine reports a setting its sidecar would not run with"),
        ]);
        host(&drt, &fake).await;

        until_placed(&drt, 1).await;
        assert_eq!(fake.connects(), 3);
        let times = fake.connect_times();
        assert_eq!(times[1] - times[0], FIRST_WAIT);
        assert_eq!(times[2] - times[1], REJECTED_WAIT);
        assert_eq!(
            fake.closes(),
            0,
            "a `connect` that fails gives nothing to close"
        );
        drt.shutdown();
    }

    #[tokio::test]
    async fn a_failure_before_the_response_stream_reports_the_engine_down() {
        let fake = engine();
        fake.refuse_calls(Some(cannot_connect("engine is unreachable")));
        let (dispatch, request) = dispatch_to(&fake).await;
        let Err(setup_error) = dispatch.generate(Context::new(request)).await else {
            panic!("the engine refuses the request");
        };
        // The outer `CannotConnect` is what the router reports an instance down
        // for; the engine's own error is its cause.
        assert_eq!(
            setup_error
                .downcast_ref::<DynamoError>()
                .map(DynamoError::error_type),
            Some(ErrorType::CannotConnect),
            "{setup_error}"
        );
        assert!(
            dynamo_runtime::error::match_error_chain(
                setup_error.as_ref(),
                &[ErrorType::Backend(BackendError::CannotConnect)],
                &[],
            ),
            "{setup_error}"
        );
    }

    #[tokio::test]
    async fn a_cancelled_request_that_fails_before_its_stream_ends_without_an_error() {
        let fake = engine();
        fake.refuse_calls(Some(cannot_connect("engine is unreachable")));
        let (dispatch, request) = dispatch_to(&fake).await;
        // The client goes away, and the engine fails the request for it. That
        // is not the engine's fault: an error here would report it down.
        let request = Context::new(request);
        request.context().stop_generating();
        let Ok(stream) = dispatch.generate(request).await else {
            panic!("a cancelled request must not fail as a pre-stream failure");
        };
        assert_eq!(stream.count().await, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn an_engine_that_does_not_open_its_stream_times_out() {
        let fake = engine();
        fake.stall_calls(true);
        let (dispatch, request) = dispatch_to(&fake).await;
        let request = request.with_establish_timeout(Some(Duration::from_secs(5)));
        let result = tokio::time::timeout(
            Duration::from_secs(60),
            dispatch.generate(Context::new(request)),
        )
        .await
        .expect("the establish timeout must end the request");
        let Err(timeout_error) = result else {
            panic!("the engine never opens a stream");
        };
        assert_eq!(
            timeout_error
                .downcast_ref::<DynamoError>()
                .map(DynamoError::error_type),
            Some(ErrorType::ResponseTimeout),
            "{timeout_error}"
        );
    }

    /// A plugin for a host that must not start: its `connect` fails the test.
    struct NeverConnects;

    #[async_trait]
    impl EnginePlugin for NeverConnects {
        fn hosts(&self) -> &[HostKind] {
            &[HostKind::Direct]
        }

        async fn connect(
            &self,
            _target: &EngineTarget,
        ) -> Result<Box<dyn EngineConnection>, DynamoError> {
            panic!("no `connect` when the host does not start")
        }
    }

    /// Discovery other processes share fails startup: direct engines are
    /// listed, not discovered.
    #[tokio::test]
    async fn shared_discovery_is_rejected() {
        let store = tempfile::tempdir().unwrap();
        let config = DistributedConfig {
            discovery_backend: dynamo_runtime::distributed::DiscoveryBackend::KvStore(
                dynamo_runtime::storage::kv::Selector::File(store.path().to_path_buf()),
            ),
            ..DistributedConfig::process_local()
        };
        let drt = DistributedRuntime::new(Runtime::from_current().unwrap(), config)
            .await
            .unwrap();
        let result = serve_direct_engines(
            &drt,
            specs(&[A]),
            Arc::new(NeverConnects),
            ENGINE,
            EngineParameters::empty(),
            options(),
        )
        .await;
        assert_eq!(
            result.err().map(|rejected| rejected.error_type()),
            Some(ErrorType::Backend(BackendError::InvalidArgument))
        );
        drt.shutdown();
    }

    // The start of the host fails with no engine in the list, and with one engine listed two
    // times, also when the two spellings of its address differ.
    #[tokio::test]
    async fn an_empty_list_and_an_engine_listed_twice_fail_the_start() {
        let drt = runtime().await;
        let start = |urls: &'static [&'static str]| {
            let drt = drt.clone();
            async move {
                let result = serve_direct_engines(
                    &drt,
                    specs(urls),
                    Arc::new(NeverConnects),
                    ENGINE,
                    EngineParameters::empty(),
                    options(),
                )
                .await;
                start_error(result)
            }
        };
        for (urls, message) in [
            (&[][..], "direct mode needs at least one engine"),
            (
                &[A, " http://127.0.0.1:30001/ "][..],
                "engine  http://127.0.0.1:30001/  is listed twice",
            ),
        ] {
            let refused = start(urls).await;
            assert_eq!(
                refused.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert_eq!(refused.message(), message);
        }
        drt.shutdown();
    }

    // The host refuses a plugin that does not list the direct host when the host starts. It
    // makes no `connect`, and it does not take the direct dispatch of the runtime.
    #[tokio::test]
    async fn a_plugin_that_does_not_list_the_direct_host_is_refused_with_no_connect() {
        let drt = runtime().await;
        let fake = engine().with_hosts([HostKind::Sidecar]);
        let result = serve_direct_engines(
            &drt,
            specs(&[A]),
            Arc::new(fake.clone()),
            ENGINE,
            EngineParameters::empty(),
            options(),
        )
        .await;
        let refused = start_error(result);
        assert_eq!(
            refused.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(
            refused.message(),
            "the plugin does not support the direct host"
        );
        assert_eq!(fake.connects(), 0);

        // A plugin that lists the direct host starts on the same runtime.
        let fake = engine();
        host(&drt, &fake).await;
        until_placed(&drt, 1).await;
        drt.shutdown();
    }

    // The plugin checks the parameters when the host starts. Parameters that it refuses fail
    // the start, and the host makes no `connect`.
    #[tokio::test]
    async fn parameters_that_the_plugin_refuses_fail_the_start_with_no_connect() {
        /// A plugin that takes no parameters.
        struct NoParameters(FakePlugin);

        #[async_trait]
        impl EnginePlugin for NoParameters {
            fn hosts(&self) -> &[HostKind] {
                self.0.hosts()
            }

            fn validate(&self, parameters: &EngineParameters) -> Result<(), EngineProviderError> {
                parameters.expect_none()
            }

            async fn connect(
                &self,
                target: &EngineTarget,
            ) -> Result<Box<dyn EngineConnection>, DynamoError> {
                self.0.connect(target).await
            }
        }

        let drt = runtime().await;
        let fake = engine();
        let result = serve_direct_engines(
            &drt,
            specs(&[A]),
            Arc::new(NoParameters(fake.clone())),
            ENGINE,
            EngineParameters::from_json(r#"{"speed": 2}"#).unwrap(),
            options(),
        )
        .await;
        let refused = start_error(result);
        assert_eq!(
            refused.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(
            refused.message(),
            "engine parameters: this engine type takes no parameters"
        );
        assert_eq!(fake.connects(), 0);
        drt.shutdown();
    }

    // A text model would be advertised as ready, and its requests would find no direct
    // dispatch. The host sees the model input in the description, after `connect`: it
    // rejects the connection, closes it one time, and connects again after 30 s.
    #[tokio::test(start_paused = true)]
    async fn an_engine_with_a_text_model_input_is_rejected() {
        let drt = runtime().await;
        let fake =
            FakePlugin::new()
                .with_entries([entry()
                    .describe(|description| description.worker.model_input = ModelInput::Text)]);
        let dispatch = host(&drt, &fake).await;

        until("the host connects again", || fake.connects() >= 2).await;
        assert_eq!(fake.order()[..3], ["connect", "close", "connect"]);
        let times = fake.connect_times();
        assert_eq!(times[1] - times[0], REJECTED_WAIT);
        assert!(endpoint_records(&drt).await.is_empty());
        assert!(cards(&drt).await.is_empty());
        assert!(dispatch.adapters.read().is_empty());
        drt.shutdown();
    }

    #[test]
    fn the_frontend_model_path_is_used_when_the_engines_is_not_on_this_host() {
        let options = DirectEngineOptions {
            namespace: "serving".to_string(),
            model_path: Some("/frontend/model".to_string()),
        };
        let applied = |engine_path: &str| {
            let mut config = WorkerConfig {
                model_name: engine_path.to_string(),
                ..WorkerConfig::default()
            };
            options.apply(&mut config);
            config.model_name
        };
        assert_eq!(applied(MODEL), MODEL);
        assert_eq!(applied("/engine/host/only"), "/frontend/model");
    }

    #[test]
    fn kv_event_publishers_are_recorded_by_rank() {
        // `idempotent` is whether each rank's publisher sends one remove per
        // block however many times it stored it.
        let recorded = |idempotent: [bool; 2]| {
            let mut runtime_data = HashMap::new();
            record_kv_event_sources(
                &mut runtime_data,
                (0..2)
                    .map(|dp_rank| KvEventSource::Zmq {
                        endpoint: format!("tcp://engine:{}", 5557 + dp_rank),
                        topic: String::new(),
                        dp_rank,
                        image_token_id: None,
                        heartbeat_timeout: None,
                        idempotent_stores: idempotent[dp_rank as usize],
                    })
                    .collect(),
                A,
            )
            .unwrap();
            runtime_data
        };
        let runtime_data = recorded([false, false]);
        assert_eq!(
            runtime_data[DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY],
            serde_json::json!({"0": "tcp://engine:5557", "1": "tcp://engine:5558"})
        );
        // Stores are idempotent only when every publisher says so.
        let idempotent = |runtime_data: &HashMap<String, serde_json::Value>| {
            runtime_data
                .get(DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY)
                .cloned()
        };
        assert_eq!(idempotent(&runtime_data), None);
        assert_eq!(idempotent(&recorded([true, false])), None);
        assert_eq!(idempotent(&recorded([true, true])), Some(true.into()));

        let push = KvEventSource::Push {
            on_ready: Box::new(|_| Ok(())),
            dp_rank: 0,
        };
        assert_eq!(
            record_kv_event_sources(&mut HashMap::new(), vec![push], A)
                .err()
                .map(|rejected| rejected.error_type()),
            Some(ErrorType::Backend(BackendError::InvalidArgument))
        );
    }

    /// An engine reports its KV publisher on loopback, which is its own host.
    /// A frontend that dials the engine at another host subscribes there.
    #[tokio::test]
    async fn a_remote_engines_loopback_kv_publisher_is_subscribed_to_at_its_host() {
        let drt = runtime().await;
        let fake =
            FakePlugin::new().with_entries([entry().with_zmq_kv_events("tcp://127.0.0.1:5557", 0)]);
        host_at(&drt, &fake, "http://10.30.1.241:30001").await;
        let card = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let cards = drt.discovery().list(DiscoveryQuery::AllModels).await;
                if let Some(card) = cards.unwrap().first() {
                    break card.deserialize_model::<ModelDeploymentCard>().unwrap();
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the engine must register its model card");
        assert_eq!(
            card.runtime_config.runtime_data[DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY],
            serde_json::json!({"0": "tcp://10.30.1.241:5557"})
        );
        drt.shutdown();
    }

    #[test]
    fn only_a_remote_engines_loopback_kv_publisher_is_rewritten() {
        let at =
            |endpoint: &str, engine_url: &str| kv_events_endpoint(endpoint.to_string(), engine_url);
        for loopback in [
            "tcp://127.0.0.1:3002",
            "tcp://localhost:3002",
            "tcp://[::1]:3002",
        ] {
            for (engine_url, host) in [
                ("http://10.30.1.241:19000", "10.30.1.241"),
                ("prefill-1:19000", "prefill-1"),
                ("http://[fd00::7]:19000/", "[fd00::7]"),
                // An address that names the default port is listed without it.
                ("http://10.30.1.241", "10.30.1.241"),
                ("http://[fd00::7]", "[fd00::7]"),
            ] {
                assert_eq!(at(loopback, engine_url), format!("tcp://{host}:3002"));
            }
            // An engine on this host: its loopback address is right as reported.
            for local in [
                "http://127.0.0.1:19000",
                "http://localhost",
                "http://0.0.0.0:19000",
                "http://[::]:19000",
                "unix:///run/engine.sock",
            ] {
                assert_eq!(at(loopback, local), loopback);
            }
        }
        let remote = "http://10.30.1.241:19000";
        assert_eq!(at("tcp://10.30.1.99:3002", remote), "tcp://10.30.1.99:3002");
        assert_eq!(at("ipc:///tmp/kv.sock", remote), "ipc:///tmp/kv.sock");
    }

    #[test]
    fn instance_ids_ignore_surrounding_whitespace_and_trailing_slashes() {
        assert_eq!(
            instance_id_for_url("http://engine:30001"),
            instance_id_for_url(" http://engine:30001/ ")
        );
        assert_ne!(
            instance_id_for_url("http://engine:30001"),
            instance_id_for_url("http://engine:30002")
        );
    }

    // The host serves the tokens payload. An entry with the frames payload or the JSON payload
    // is off: the host registers the tokens entry only. A connection that has only such
    // entries is rejected.
    #[tokio::test]
    async fn an_entry_with_the_frames_or_the_json_payload_is_off() {
        let drt = runtime().await;
        let fake =
            FakePlugin::new().with_entries([entry(), FakeEntry::frames(), FakeEntry::json()]);
        let dispatch = host(&drt, &fake).await;

        until_placed(&drt, 1).await;
        let namespace = WorkerConfig::default().namespace;
        let placed = drt
            .discovery()
            .list(DiscoveryQuery::NamespacedEndpoints { namespace })
            .await
            .unwrap();
        assert_eq!(placed.len(), 1, "{placed:?}");
        assert_eq!(cards(&drt).await.len(), 1);
        assert_eq!(dispatch.adapters.read().len(), 1);
        assert_eq!(fake.closes(), 0);
        drt.shutdown();

        assert_eq!(
            rejection([FakeEntry::frames(), FakeEntry::json()]).await,
            "the connection has no entry that the host serves: \
             the frames payload is not built on this branch; \
             the JSON payload is not built on this branch"
        );
    }

    // The host serves one entry for each engine. A connection with no entries, with two
    // entries to serve, or with two entries of one endpoint name is rejected. A connection
    // with one entry is registered.
    #[tokio::test]
    async fn a_connection_that_does_not_have_one_entry_to_serve_is_rejected() {
        let second = || {
            entry().describe(|description| {
                description.worker.endpoint = "second".to_string();
            })
        };
        assert_eq!(rejection([]).await, NO_ENTRIES);
        assert_eq!(rejection([entry(), second()]).await, MORE_THAN_ONE_ENTRY);
        assert_eq!(
            rejection([entry(), entry()]).await,
            "two entries have the endpoint name 'generate'"
        );

        let drt = runtime().await;
        let fake = engine();
        let dispatch = host(&drt, &fake).await;
        until_placed(&drt, 1).await;
        assert_eq!(cards(&drt).await.len(), 1);
        assert_eq!(
            dispatch.adapters.read().keys().copied().collect::<Vec<_>>(),
            [instance_id_for_url(A)]
        );
        assert_eq!(fake.order(), ["connect"]);
        drt.shutdown();
    }

    // Each rule that rejects a connection on this branch, with the reason that the host logs.
    #[tokio::test]
    async fn each_rejection_is_logged_with_its_reason() {
        let no_served_name = entry().describe(|description| {
            description.model.clear();
            description.served_model_name = None;
        });
        let no_shape = entry().describe(|description| description.shapes = Shapes::default());
        let prefill_frames = FakeEntry::frames().describe(|description| {
            description.worker.disaggregation_mode = DisaggregationMode::Prefill;
        });
        let no_block_size = entry()
            .with_zmq_kv_events("tcp://127.0.0.1:5557", 0)
            .describe(|description| description.tokens = None);
        let text_input =
            entry().describe(|description| description.worker.model_input = ModelInput::Text);
        let same_name = FakeEntry::frames().describe(|description| {
            description.worker.endpoint = "generate".to_string();
        });

        assert_eq!(
            rejection([no_served_name]).await,
            "the entry 'generate' has no served name"
        );
        assert_eq!(
            rejection([no_shape]).await,
            "the entry 'generate' has no shape"
        );
        assert_eq!(
            rejection([entry(), prefill_frames]).await,
            "the entry 'frames' has the role prefill, which the frames payload does not have"
        );
        assert_eq!(
            rejection([no_block_size]).await,
            "the entry 'generate' has KV event sources and no KV block size"
        );
        let text_input = rejection([text_input]).await;
        assert!(
            text_input.starts_with(
                "the entry 'generate': LLMEngine (token pipeline) requires ModelInput::Tokens; got 'text'"
            ),
            "{text_input}"
        );
        assert_eq!(
            rejection([entry(), same_name]).await,
            "two entries have the endpoint name 'generate'"
        );
        assert_eq!(
            rejection([entry().with_pushed_kv_events(0)]).await,
            PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST
        );
    }

    // One event for each entry of the connection, each time the host registers a connection:
    // the entry that the host serves, and an entry that is off with the reason.
    #[tokio::test(start_paused = true)]
    async fn the_capability_report_has_one_event_for_each_entry() {
        let drt = runtime().await;
        let fake = FakePlugin::new().with_entries([entry(), FakeEntry::frames()]);
        let log = capture_log();
        host(&drt, &fake).await;
        until_placed(&drt, 1).await;

        let reports = log.lines_with("capability report");
        assert_eq!(reports.len(), 2, "{}", log.text());
        let instance_id = instance_id_for_url(A);
        for report in &reports {
            for text in [
                "INFO".to_string(),
                format!("engine={ENGINE}"),
                format!("instance_id={instance_id}"),
                "host=direct".to_string(),
                r#""tokens_payload":"on""#.to_string(),
                r#""frames_payload":"off: not built on this branch""#.to_string(),
                r#""connect_again":"on: in the process""#.to_string(),
                r#""admission_gate":"off: the direct host has no admission gate""#.to_string(),
                r#""drain":"on: the drain window of the HTTP service""#.to_string(),
            ] {
                assert!(report.contains(&text), "'{text}' is not in: {report}");
            }
        }
        for text in [
            "endpoint=generate",
            "model=direct-test-model",
            "payload=tokens",
            "entry=on ",
            r#""hold":"off: the entry has no readiness signal""#,
        ] {
            assert!(
                reports[0].contains(text),
                "'{text}' is not in: {}",
                reports[0]
            );
        }
        for text in [
            "endpoint=frames",
            "payload=frames",
            "entry=off: the frames payload is not built on this branch",
        ] {
            assert!(
                reports[1].contains(text),
                "'{text}' is not in: {}",
                reports[1]
            );
        }

        // The host registers the next connection of the engine: it reports again.
        fake.lose(engine_shutdown("engine stopped"));
        until("the host connects again", || fake.connects() == 2).await;
        until_placed(&drt, 1).await;
        assert_eq!(log.lines_with("capability report").len(), 4);
        drt.shutdown();
    }

    // The target that the host builds for each `connect`: the address as the operator listed
    // it, the direct host, the namespace of the frontend, the instance id of the address, the
    // parameters, a limit of 30 s, and no runtime handle. The records of the engine are in
    // that namespace.
    #[tokio::test(start_paused = true)]
    async fn each_connect_gets_the_target_of_the_engine() {
        let drt = runtime().await;
        let fake = engine();
        let parameters = EngineParameters::from_json(r#"{"speed": 2}"#).unwrap();
        let options = DirectEngineOptions {
            namespace: "serving".to_string(),
            model_path: None,
        };
        serve_direct_engines(
            &drt,
            specs(&[A]),
            Arc::new(fake.clone()),
            ENGINE,
            parameters.clone(),
            options,
        )
        .await
        .unwrap();
        let is_the_target = |target: EngineTarget| {
            assert_eq!(target.addresses, [A]);
            assert_eq!(target.url(), A);
            assert_eq!(target.host, HostKind::Direct);
            assert_eq!(target.worker.namespace, "serving");
            assert_eq!(target.instance_id, instance_id_for_url(A));
            assert_eq!(target.parameters, parameters);
            assert_eq!(target.connect_timeout, Duration::from_secs(30));
            assert!(target.runtime.is_none());
        };

        until_cards(&drt, 1).await;
        assert_eq!(fake.connects(), 1);
        is_the_target(fake.last_target().unwrap());
        let serving = DiscoveryQuery::NamespacedEndpoints {
            namespace: "serving".to_string(),
        };
        assert_eq!(drt.discovery().list(serving).await.unwrap().len(), 1);
        assert!(endpoint_records(&drt).await.is_empty());

        fake.lose(engine_shutdown("engine stopped"));
        until("the host connects again", || fake.connects() == 2).await;
        is_the_target(fake.last_target().unwrap());
        drt.shutdown();
    }

    // The instance id of an engine is the hash of its address. The records and the dispatch
    // entry of the engine have it, and it is the same after the host connects again.
    #[tokio::test(start_paused = true)]
    async fn the_instance_id_of_an_engine_is_the_same_after_each_connect() {
        let drt = runtime().await;
        let fake = engine();
        let dispatch = host(&drt, &fake).await;
        let instance_id = instance_id_for_url(A);
        let is_the_engine = |records: Vec<Instance>| {
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].instance_id, instance_id);
            assert!(
                matches!(&records[0].transport, TransportType::Direct(url) if url == A),
                "{:?}",
                records[0].transport
            );
        };
        let dispatch_keys = || dispatch.adapters.read().keys().copied().collect::<Vec<_>>();

        until_placed(&drt, 1).await;
        is_the_engine(endpoint_records(&drt).await);
        assert_eq!(dispatch_keys(), [instance_id]);

        fake.lose(engine_shutdown("engine stopped"));
        until("the host connects again", || fake.connects() == 2).await;
        until_placed(&drt, 1).await;
        is_the_engine(endpoint_records(&drt).await);
        assert_eq!(dispatch_keys(), [instance_id]);
        assert_eq!(fake.last_target().unwrap().instance_id, instance_id);
        assert_eq!(call(&dispatch).await.len(), 2);
        drt.shutdown();
    }

    // A `connect` that does not return: the host drops it one second after its limit of
    // 30 s, waits, and connects again.
    #[tokio::test(start_paused = true)]
    async fn a_connect_that_does_not_end_is_dropped_at_its_limit() {
        let drt = runtime().await;
        let fake = engine();
        fake.hang_connect();
        host(&drt, &fake).await;

        until("the host connects again", || fake.connects() == 2).await;
        let times = fake.connect_times();
        assert_eq!(
            times[1] - times[0],
            CONNECT_LIMIT + CONNECT_TIMER_MARGIN + FIRST_WAIT
        );
        assert_eq!(CONNECT_LIMIT, Duration::from_secs(30));
        assert_eq!(fake.dropped_connects(), 1);
        assert_eq!(fake.closes(), 0);
        drt.shutdown();
    }

    // A shutdown while `connect` runs: the host drops the `connect` and stops. There is no
    // connection, so the host calls no `close`.
    #[tokio::test]
    async fn a_shutdown_cancels_a_connect() {
        let drt = runtime().await;
        let fake = engine();
        fake.hang_connect();
        let dispatch = host(&drt, &fake).await;
        until("`connect` is called", || fake.connects() == 1).await;
        assert_eq!(fake.dropped_connects(), 0);

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(5), dispatch.stopped())
            .await
            .expect("a shutdown cancels the `connect`");
        assert_eq!(fake.dropped_connects(), 1);
        assert_eq!(fake.order(), ["connect"]);
        assert!(dispatch.adapters.read().is_empty());
    }

    // A shutdown while the host waits for the next `connect`: the host stops at once. The
    // clock is paused, so a host that waits to the end of its first wait fails the test.
    #[tokio::test(start_paused = true)]
    async fn a_shutdown_ends_the_wait_before_the_next_connect() {
        let drt = runtime().await;
        let fake = engine();
        fake.set_up(false);
        let dispatch = host(&drt, &fake).await;
        until("`connect` is called", || fake.connects() == 1).await;

        drt.shutdown();
        tokio::time::timeout(FIRST_WAIT / 2, dispatch.stopped())
            .await
            .expect("a shutdown ends the wait");
        assert_eq!(fake.order(), ["connect"]);
    }

    // The connection is lost while a call is open, and `close` of the plugin does not
    // return. Before `close` returns: the records and the dispatch entry are gone, the open
    // call ended with an engine-shutdown error, and a new request finds no engine.
    #[tokio::test(start_paused = true)]
    async fn a_lost_connection_is_withdrawn_and_its_open_calls_end_before_close_returns() {
        let drt = runtime().await;
        let fake = engine();
        fake.hold_calls();
        fake.hang_close();
        let dispatch = host(&drt, &fake).await;
        until_placed(&drt, 1).await;
        assert_eq!(cards(&drt).await.len(), 1);
        let mut open = dispatch
            .generate(Context::new(routed_request()))
            .await
            .expect("the engine takes the request");
        assert_eq!(fake.held(), 1);

        let lost_at = Instant::now();
        fake.lose(engine_shutdown("engine stopped"));
        until("the host closes the connection", || fake.closes() == 1).await;
        assert!(lost_at.elapsed() < CLOSE_LIMIT, "`close` did not return");
        assert!(endpoint_records(&drt).await.is_empty());
        assert!(cards(&drt).await.is_empty());
        assert!(dispatch.adapters.read().is_empty());

        let terminal = tokio::time::timeout(Duration::from_secs(1), open.next())
            .await
            .expect("the open call did not end")
            .expect("the terminal item");
        assert_eq!(
            terminal
                .error
                .expect("an engine-shutdown error")
                .error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert_eq!(
            refused_call(&dispatch).await,
            Some(ErrorType::CannotConnect)
        );
        assert!(lost_at.elapsed() < CLOSE_LIMIT, "`close` did not return");
        assert_eq!(fake.order(), ["connect", "close"]);
        drt.shutdown();
    }

    // `close` of the plugin does not return. The host stops it at 10 s, waits, and connects
    // again. It does not call `close` of that connection a second time.
    #[tokio::test(start_paused = true)]
    async fn close_runs_one_time_and_has_a_limit_of_ten_seconds() {
        let drt = runtime().await;
        let fake = engine();
        fake.hang_close();
        host(&drt, &fake).await;
        until_placed(&drt, 1).await;

        let lost_at = Instant::now();
        fake.lose(engine_shutdown("engine stopped"));
        until("the host connects again", || fake.connects() == 2).await;
        let again = fake.connect_times()[1] - lost_at;
        assert!(
            again >= CLOSE_LIMIT + FIRST_WAIT && again < CLOSE_LIMIT + FIRST_WAIT * 2,
            "{again:?}"
        );
        assert_eq!(CLOSE_LIMIT, Duration::from_secs(10));
        assert_eq!(fake.order(), ["connect", "close", "connect"]);

        until_placed(&drt, 1).await;
        assert_eq!(fake.closes(), 1);
        drt.shutdown();
    }

    // An entry that is not ready when the host connects: the host registers its model card
    // and its call wrapper, and no endpoint record, so routers place no request on it. A
    // request that a router addressed to it before the hold still reaches the engine. When
    // the entry is ready, the host registers the endpoint record.
    #[tokio::test]
    async fn an_entry_that_is_not_ready_at_connect_has_its_card_and_no_placement() {
        let drt = runtime().await;
        let (ready, readiness) = watch::channel(false);
        let fake = FakePlugin::new().with_entries([entry().with_readiness(readiness)]);
        let log = capture_log();
        let dispatch = host(&drt, &fake).await;

        until_cards(&drt, 1).await;
        until("the host registers the entry", || {
            !log.lines_with("serving engine directly").is_empty()
        })
        .await;
        assert!(endpoint_records(&drt).await.is_empty());
        let reports = log.lines_with("capability report");
        assert_eq!(reports.len(), 1, "{}", log.text());
        assert!(reports[0].contains(r#""hold":"on""#), "{}", reports[0]);

        let items = call(&dispatch).await;
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|item| item.error.is_none()));
        assert_eq!(fake.served(), 1);

        ready.send(true).unwrap();
        until_placed(&drt, 1).await;
        assert_eq!(cards(&drt).await.len(), 1);
        assert_eq!(fake.order(), ["connect"]);
        drt.shutdown();
    }

    // The entry goes on hold while a call is open: the endpoint record goes, the model card
    // and the dispatch entry stay, and the open call continues to its end. When the entry is
    // ready again, the endpoint record returns. The connection is the same.
    #[tokio::test]
    async fn a_hold_takes_the_entry_out_of_placement_and_keeps_its_open_calls() {
        let drt = runtime().await;
        let (ready, readiness) = watch::channel(true);
        let fake = FakePlugin::new().with_entries([entry().with_readiness(readiness)]);
        fake.hold_calls();
        let dispatch = host(&drt, &fake).await;
        until_placed(&drt, 1).await;
        let open = dispatch
            .generate(Context::new(routed_request()))
            .await
            .expect("the engine takes the request");
        assert_eq!(fake.held(), 1);

        ready.send(false).unwrap();
        until_placed(&drt, 0).await;
        assert_eq!(cards(&drt).await.len(), 1);
        assert_eq!(dispatch.adapters.read().len(), 1);
        assert_eq!(fake.held(), 1, "the open call continues");

        fake.release_calls();
        let items: Vec<_> = tokio::time::timeout(Duration::from_secs(5), open.collect())
            .await
            .expect("the open call did not end");
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|item| item.error.is_none()));

        ready.send(true).unwrap();
        until_placed(&drt, 1).await;
        assert_eq!(cards(&drt).await.len(), 1);
        assert_eq!(fake.order(), ["connect"]);
        drt.shutdown();
    }

    // The plugin drops the sender of the readiness signal: the last value stays. An entry
    // that was on hold stays out of placement, and the host still follows the loss of the
    // connection.
    #[tokio::test(start_paused = true)]
    async fn the_last_readiness_stays_when_the_plugin_drops_its_sender() {
        let drt = runtime().await;
        let (ready, readiness) = watch::channel(true);
        let fake = FakePlugin::new().with_entries([entry().with_readiness(readiness)]);
        let dispatch = host(&drt, &fake).await;
        until_placed(&drt, 1).await;

        ready.send(false).unwrap();
        until_placed(&drt, 0).await;
        drop(ready);
        tokio::time::sleep(PLACEMENT_RETRY_INTERVAL * 5).await;
        assert!(endpoint_records(&drt).await.is_empty());
        assert_eq!(cards(&drt).await.len(), 1);
        assert_eq!(dispatch.adapters.read().len(), 1);
        assert_eq!(fake.order(), ["connect"]);

        fake.set_up(false);
        fake.lose(engine_shutdown("engine stopped"));
        until_cards(&drt, 0).await;
        until("the host closes the connection", || fake.closes() == 1).await;
        assert!(dispatch.adapters.read().is_empty());
        drt.shutdown();
    }

    // The host stops. The engine serves for the drain window: a request that the HTTP
    // service admitted still reaches it. Then the host withdraws the entry and closes the
    // connection one time, and makes no `connect`.
    #[tokio::test(start_paused = true)]
    async fn a_host_stop_keeps_the_engine_for_the_drain_window() {
        let drt = runtime().await;
        let fake = engine();
        let drain = Duration::from_secs(60);
        let dispatch = serve_direct_engines_with_shutdown_drain(
            &drt,
            specs(&[A]),
            Arc::new(fake.clone()),
            ENGINE,
            EngineParameters::empty(),
            options(),
            drain,
        )
        .await
        .unwrap();
        until_placed(&drt, 1).await;

        let stopped_at = Instant::now();
        drt.shutdown();
        tokio::time::sleep(drain / 2).await;
        assert_eq!(fake.order(), ["connect"]);
        assert_eq!(call(&dispatch).await.len(), 2);
        assert_eq!(fake.served(), 1);

        tokio::time::timeout(TEST_LIMIT, dispatch.stopped())
            .await
            .expect("the host stops after the drain window");
        assert!(stopped_at.elapsed() >= drain);
        assert!(stopped_at.elapsed() < drain + FIRST_WAIT);
        assert_eq!(fake.order(), ["connect", "close"]);
        assert!(dispatch.adapters.read().is_empty());
        assert_eq!(
            refused_call(&dispatch).await,
            Some(ErrorType::CannotConnect)
        );
    }
}
