// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A bridge from an engine factory that builds an [`LLMEngine`] to the connection interface.
//!
//! [`LegacyPlugin`] is an [`EnginePlugin`] over an [`EngineFactory`] or an [`EngineProvider`].
//! A host of the connection interface then serves an engine crate that implements
//! [`LLMEngine`], with no change in that crate. Each hook of the engine does what it does
//! behind a host that calls the engine itself:
//!
//! | Connection interface | The engine |
//! |---|---|
//! | `connect` | The factory, then `start` with the instance id. A failed `start` runs `cleanup` |
//! | The one tokens entry | The `EngineConfig` of `start`, in the `WorkerConfig` of the factory |
//! | `Entry.readiness` | `readiness` |
//! | `Entry.kv_events` | `kv_event_sources`, asked only if KV routing is on |
//! | `Description.release` | The encoder-result rule, if the role is encode |
//! | `Serving<Tokens>::call` | `is_cleanup_request` for a release request, then `generate`. `abort` is the abort of the call |
//! | `lost` | `engine_lost` |
//! | `close` | `cleanup`, one time |
//!
//! The bridge calls no other hook: the hosts have no part for the metrics, the canary, the
//! controls, the updates, the endpoint handoff and the quiescence of an engine.
//!
//! A factory that builds a raw engine or an action engine is refused: those payloads are not
//! built on this branch. So is a factory that builds no engine, a node task, or more than one
//! engine.
//!
//! The engine factory API is in this module: [`EngineProvider`], [`EngineFactory`],
//! [`FactoryTarget`], [`EngineBuild`], [`EngineKind`], [`NodeTask`] and [`EngineHost`]. An
//! engine crate imports it from `plugins`, which re-exports it. No host names it: a host has
//! the plugin that the registry made from the provider
//! ([`EnginePluginRegistry::register_legacy`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use dynamo_frontend_protocols::worker::preprocessor::RELEASE_ENCODER_RESULT;
use dynamo_runtime::DistributedRuntime;
use futures::future::BoxFuture;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use crate::connection::{
    CallContext, Description, EngineConnection, EngineParameters, EnginePlugin,
    EngineProviderError, EngineTarget, Entry, EntryList, EntryServing, HostKind, ItemStream,
    ReleaseRule, ReplyStream, Serving, Shapes, TokenDescription, TokenHead, TokenInput, Tokens,
};
use crate::disagg::DisaggregationMode;
use crate::engine::{
    EngineConfig, GenerateContext, LLMEngine, LLMEngineOutput, LlmRegistration,
    PreprocessedRequest, RawEngine,
};
use crate::error::{DynamoError, engine_shutdown, invalid_argument};
use crate::experimental::actions::ActionEngine;
use crate::host::NOT_BUILT;
use crate::host::accept::{MORE_THAN_ONE_ENTRY, NO_ENTRIES};
use crate::plugins::{EnginePluginRegistry, EnginePluginRegistryError};
use crate::worker::WorkerConfig;

/// The kind of the host, under its name in the engine factory API.
pub type EngineHost = HostKind;

/// One engine that the bridge asks an engine factory to build.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FactoryTarget {
    /// The address of the native API of the engine: the first address of the target of the
    /// `connect`. The factory parses it.
    pub url: String,
    /// The host that serves what the factory builds.
    pub host: EngineHost,
    /// The worker settings of the host. The factory returns them with what the engine
    /// reports filled in: its model, its role and anything else the engine owns.
    pub worker: WorkerConfig,
}

impl FactoryTarget {
    pub fn new(url: impl Into<String>, host: EngineHost, worker: WorkerConfig) -> Self {
        Self {
            url: url.into(),
            host,
            worker,
        }
    }
}

/// An engine that an engine factory builds, tagged by request modality: `Llm` has the token
/// pipeline, `Raw` takes and gives JSON for media, `Action` takes and gives opaque frames.
/// The bridge serves an `Llm` engine and refuses the two others.
#[derive(Clone)]
#[non_exhaustive]
pub enum EngineKind {
    Llm(Arc<dyn LLMEngine>),
    Raw(Arc<dyn RawEngine>),
    /// Experimental. See [`crate::experimental::actions`].
    Action(Arc<dyn ActionEngine>),
}

/// What a factory builds for one target.
#[non_exhaustive]
pub enum EngineBuild {
    /// The engines that the target serves, each with the worker settings to host it with.
    /// The bridge serves a build of one engine ([`EngineBuild::one`]).
    Engines(Vec<(EngineKind, WorkerConfig)>),
    /// The target serves nothing itself, such as a follower node of a multi-node engine. The
    /// bridge refuses it.
    Node(NodeTask),
}

impl EngineBuild {
    /// One engine and the worker settings to host it with.
    pub fn one(engine: EngineKind, config: WorkerConfig) -> Self {
        Self::Engines(vec![(engine, config)])
    }
}

/// The work of a node that serves no engine, until `shutdown` is cancelled, given the runtime
/// of the host.
pub type NodeTask = Box<
    dyn FnOnce(DistributedRuntime, CancellationToken) -> BoxFuture<'static, Result<(), DynamoError>>
        + Send,
>;

/// Builds the engine that talks to one target, usually by asking the engine what it is.
///
/// The bridge calls it in each `connect`, and a host can drop a `connect` at an await. So a
/// factory must not cache a failed connection, and it must be cancel-safe: dropping its future
/// must release what it started.
pub type EngineFactory = Arc<
    dyn Fn(FactoryTarget) -> BoxFuture<'static, Result<EngineBuild, DynamoError>> + Send + Sync,
>;

/// Parses the parameters of one engine type and creates its factory. The bridge calls it when
/// a host resolves the engine type, to check the parameters, and in each `connect`.
pub type EngineProvider =
    Arc<dyn Fn(&EngineParameters) -> Result<EngineFactory, EngineProviderError> + Send + Sync>;

impl EnginePluginRegistry {
    /// Register an engine type that has a provider of an engine factory and no plugin object,
    /// for the hosts in `hosts`. The registry holds a [`LegacyPlugin`] over the provider.
    pub fn register_legacy(
        &mut self,
        name: impl Into<String>,
        hosts: &[EngineHost],
        provider: EngineProvider,
    ) -> Result<(), EnginePluginRegistryError> {
        let plugin = LegacyPlugin::from_provider(hosts.iter().copied(), provider);
        self.register_plugin(name, Arc::new(plugin))
    }

    /// [`register_legacy`](Self::register_legacy), under the name that an engine crate with a
    /// provider calls.
    #[doc(hidden)]
    pub fn register(
        &mut self,
        name: impl Into<String>,
        hosts: &[EngineHost],
        provider: EngineProvider,
    ) -> Result<(), EnginePluginRegistryError> {
        self.register_legacy(name, hosts, provider)
    }
}

/// Where the bridge gets the factory of a `connect`.
enum Source {
    Factory(EngineFactory),
    Provider(EngineProvider),
}

/// An [`EnginePlugin`] over an engine factory that builds one [`LLMEngine`].
pub struct LegacyPlugin {
    hosts: Vec<HostKind>,
    source: Source,
}

impl LegacyPlugin {
    /// A plugin over `factory`, for the hosts in `hosts`. The parameters of the target are
    /// not read: the factory has its settings.
    pub fn new(hosts: impl IntoIterator<Item = HostKind>, factory: EngineFactory) -> Self {
        Self {
            hosts: hosts.into_iter().collect(),
            source: Source::Factory(factory),
        }
    }

    /// A plugin over `provider`, for the hosts in `hosts`. `validate` asks the provider if it
    /// takes the parameters. Each `connect` makes the factory from the parameters of its
    /// target.
    pub fn from_provider(
        hosts: impl IntoIterator<Item = HostKind>,
        provider: EngineProvider,
    ) -> Self {
        Self {
            hosts: hosts.into_iter().collect(),
            source: Source::Provider(provider),
        }
    }

    fn factory(&self, parameters: &EngineParameters) -> Result<EngineFactory, DynamoError> {
        match &self.source {
            Source::Factory(factory) => Ok(factory.clone()),
            Source::Provider(provider) => {
                provider(parameters).map_err(|error| invalid_argument(error.to_string()))
            }
        }
    }
}

#[async_trait]
impl EnginePlugin for LegacyPlugin {
    fn hosts(&self) -> &[HostKind] {
        &self.hosts
    }

    fn validate(&self, parameters: &EngineParameters) -> Result<(), EngineProviderError> {
        match &self.source {
            Source::Factory(_) => Ok(()),
            Source::Provider(provider) => provider(parameters).map(drop),
        }
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        let factory = self.factory(&target.parameters)?;
        let build = factory(FactoryTarget::new(
            target.url(),
            target.host,
            target.worker.clone(),
        ))
        .await?;
        let (engine, worker) = one_token_engine(build)?;

        let cleanup = Arc::new(Cleanup {
            engine: engine.clone(),
            host: target.host,
            url: target.url().to_string(),
            done: AtomicBool::new(false),
        });
        let config = start_to_its_end(engine.clone(), cleanup.clone(), target.instance_id).await?;
        // A host asks an engine for its KV event sources only if it routes on them.
        let kv_events = if worker.enable_kv_routing {
            match engine.kv_event_sources().await {
                Ok(sources) => sources,
                Err(error) => {
                    cleanup.run().await;
                    return Err(error);
                }
            }
        } else {
            Vec::new()
        };

        let role = worker.disaggregation_mode;
        let serving = Arc::new(LegacyServing {
            engine: engine.clone(),
            role,
        });
        let mut entry = Entry::new(description(config, worker), EntryServing::Tokens(serving))
            .with_kv_events(kv_events);
        if let Some(readiness) = engine.readiness() {
            entry = entry.with_readiness(readiness);
        }
        Ok(Box::new(LegacyConnection {
            engine,
            entries: EntryList::new(vec![entry]),
            cleanup,
        }))
    }
}

/// The one [`LLMEngine`] of a build, with the worker settings that the factory gave for it.
fn one_token_engine(build: EngineBuild) -> Result<(Arc<dyn LLMEngine>, WorkerConfig), DynamoError> {
    let mut engines = match build {
        EngineBuild::Engines(engines) => engines,
        // A node that serves no engine is a connection with no entries.
        EngineBuild::Node(_) => return Err(invalid_argument(NO_ENTRIES)),
    };
    match engines.len() {
        0 => return Err(invalid_argument(NO_ENTRIES)),
        1 => {}
        _ => return Err(invalid_argument(MORE_THAN_ONE_ENTRY)),
    }
    match engines.remove(0) {
        (EngineKind::Llm(engine), worker) => Ok((engine, worker)),
        (EngineKind::Raw(_), _) => Err(invalid_argument(format!(
            "a RawEngine has the JSON payload, which is {NOT_BUILT}"
        ))),
        (EngineKind::Action(_), _) => Err(invalid_argument(format!(
            "an ActionEngine has the frames payload, which is {NOT_BUILT}"
        ))),
    }
}

/// Run `start` of the engine in a task, and wait for its result.
///
/// An [`LLMEngine`] makes `cleanup` safe only after `start` returned, and a host can drop
/// `connect` at an await. So `start` does not run on the future of `connect`. If the host drops
/// that future, the task runs `start` to its end and then `cleanup`.
async fn start_to_its_end(
    engine: Arc<dyn LLMEngine>,
    cleanup: Arc<Cleanup>,
    instance_id: u64,
) -> Result<EngineConfig, DynamoError> {
    let (result_tx, result_rx) = oneshot::channel();
    tokio::spawn(
        async move {
            let result = engine.start(instance_id).await;
            // A failed `start` can leave a part of the engine. `cleanup` releases it.
            if result.is_err() {
                cleanup.run().await;
            }
            // Nobody waits: the host dropped `connect`, so no connection gets the engine.
            if result_tx.send(result).is_err() {
                cleanup.run().await;
            }
        }
        .in_current_span(),
    );
    result_rx
        .await
        .unwrap_or_else(|_| Err(engine_shutdown("the task that starts the engine stopped")))
}

/// The description of the tokens entry: what `start` reported, in the worker settings that the
/// factory gave.
fn description(config: EngineConfig, worker: WorkerConfig) -> Description {
    let mut description = Description::new(config.model, worker);
    description.served_model_name = config.served_model_name;
    description.model_aliases = config.model_aliases;
    description.runtime_data = config.runtime_data;
    description.shapes = Shapes::ONE_IN_MANY_OUT;
    if description.role().is_encode() {
        description.release = ReleaseRule::EncoderResult;
    }
    description.tokens = config.llm.map(|registration| {
        // All fields, so that a new field of the registration does not compile until it is
        // copied.
        let LlmRegistration {
            context_length,
            kv_cache_block_size,
            total_kv_blocks,
            max_num_seqs,
            max_num_batched_tokens,
            max_gpu_lora_count,
            data_parallel_size,
            data_parallel_start_rank,
            enable_eagle,
            bootstrap_host,
            bootstrap_port,
        } = registration;
        TokenDescription {
            context_length,
            kv_cache_block_size,
            total_kv_blocks,
            max_num_seqs,
            max_num_batched_tokens,
            max_gpu_lora_count,
            data_parallel_size,
            data_parallel_start_rank,
            enable_eagle,
            bootstrap_host,
            bootstrap_port,
        }
    });
    description
}

/// Runs `cleanup` of the engine one time: at `close`, at a `connect` that fails after `start`,
/// or in a task when the last owner is dropped first. A host can drop a connection with no
/// `close`, and a `connect` at an await.
struct Cleanup {
    engine: Arc<dyn LLMEngine>,
    host: HostKind,
    url: String,
    done: AtomicBool,
}

impl Cleanup {
    async fn run(&self) {
        if !self.done.swap(true, Ordering::SeqCst) {
            cleanup_engine(&self.engine, self.host, &self.url).await;
        }
    }
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        if *self.done.get_mut() {
            return;
        }
        let engine = self.engine.clone();
        let host = self.host;
        let url = std::mem::take(&mut self.url);
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                runtime.spawn(async move { cleanup_engine(&engine, host, &url).await });
            }
            Err(_) => tracing::warn!(
                %url,
                "the engine connection was dropped with no runtime; engine cleanup did not run"
            ),
        }
    }
}

/// Call `cleanup` and log its error. `close` gives no error to the host.
async fn cleanup_engine(engine: &Arc<dyn LLMEngine>, host: HostKind, url: &str) {
    let Err(cleanup_error) = engine.cleanup().await else {
        return;
    };
    match host {
        HostKind::Direct => tracing::warn!(%url, %cleanup_error, "engine cleanup failed"),
        HostKind::Sidecar => tracing::error!(error = %cleanup_error, "engine cleanup failed"),
    }
}

struct LegacyConnection {
    engine: Arc<dyn LLMEngine>,
    entries: EntryList,
    cleanup: Arc<Cleanup>,
}

#[async_trait]
impl EngineConnection for LegacyConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn lost(&self) -> DynamoError {
        self.engine.engine_lost().await
    }

    async fn close(&self) {
        self.cleanup.run().await;
    }
}

struct LegacyServing {
    engine: Arc<dyn LLMEngine>,
    role: DisaggregationMode,
}

impl LegacyServing {
    /// True if the request has the release mark and the engine does not take it as a release:
    /// the role is not encode, the request has an input for the model, or the engine does not
    /// know the release.
    fn is_bad_release(&self, request: &PreprocessedRequest) -> bool {
        let has_release_mark = request
            .extra_args
            .as_ref()
            .and_then(|args| args.get(RELEASE_ENCODER_RESULT))
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        has_release_mark
            && (!self.role.is_encode()
                || !request.is_encoder_result_release()
                || !self.engine.is_cleanup_request(request))
    }
}

#[async_trait]
impl Serving<Tokens> for LegacyServing {
    async fn call(
        &self,
        head: TokenHead,
        mut input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        let request = head.join_first(&mut input).await?;
        if self.is_bad_release(&request) {
            return Err(invalid_argument(
                "unsupported or malformed encoder result release",
            ));
        }

        // `abort` gets the context that `generate` gets: an engine can find the call by the
        // address of that `Arc`.
        let context = ctx.inner_arc();
        let abort_engine = self.engine.clone();
        let abort_context = context.clone();
        ctx.on_abort(move || {
            let engine = abort_engine.clone();
            let context = abort_context.clone();
            async move { engine.abort(context).await }
        });

        let generate_context = GenerateContext::with_first_token_notifier(
            context,
            ctx.first_token_notifier().cloned(),
            ctx.metadata().clone(),
        );
        let stream = self.engine.generate(request, generate_context).await?;
        Ok(((), stream))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use dynamo_runtime::engine::AsyncEngineContext;
    use dynamo_runtime::pipeline::{ManyIn, ManyOut};
    use futures::future::BoxFuture;
    use futures::stream::BoxStream;
    use futures::{FutureExt, StreamExt};
    use tokio::sync::{Notify, watch};

    use super::*;
    use crate::connection::{KvEventSource, PayloadKind};
    use crate::engine::{FinishReason, RawEngine, chunk};
    use crate::error::{BackendError, ErrorType, cannot_connect};
    use crate::experimental::actions::{ActionEngine, ActionFrame, ActionResponse};
    use crate::host::accept::accept;
    use crate::testing::{
        ConformanceMode, mock_context, request_with_max_tokens, run_plugin_conformance, token_call,
        token_call_with_context, tokens_serving,
    };

    const URL: &str = "http://127.0.0.1:30001";
    const MODEL: &str = "org/model";

    /// What the test controls of the engines that the factory builds, and what they saw.
    #[derive(Default)]
    struct OldState {
        /// The targets that the factory got.
        targets: parking_lot::Mutex<Vec<FactoryTarget>>,
        /// The calls of the hooks, in order.
        order: parking_lot::Mutex<Vec<&'static str>>,
        /// The worker id of each `start`.
        starts: parking_lot::Mutex<Vec<u64>>,
        start_fails: AtomicBool,
        /// `start` waits for `start_released` while this is set.
        start_hangs: AtomicBool,
        start_released: Notify,
        cleanups: AtomicUsize,
        cleanup_fails: AtomicBool,
        lost: Notify,
        kv_event_asks: AtomicUsize,
        kv_events_fail: AtomicBool,
        readiness: parking_lot::Mutex<Option<watch::Receiver<bool>>>,
        /// What `is_cleanup_request` answers.
        knows_the_release: AtomicBool,
        /// The request of each `generate`.
        requests: parking_lot::Mutex<Vec<PreprocessedRequest>>,
        /// The metadata of the context of each `generate`.
        metadata: parking_lot::Mutex<Vec<BTreeMap<String, String>>>,
        /// The address of the context of each `generate` and of each `abort`.
        generate_contexts: parking_lot::Mutex<Vec<usize>>,
        abort_contexts: parking_lot::Mutex<Vec<usize>>,
    }

    fn address(context: &Arc<dyn AsyncEngineContext>) -> usize {
        Arc::as_ptr(context) as *const () as usize
    }

    /// An engine that gives one token chunk for each token that the request asks for.
    struct OldEngine {
        state: Arc<OldState>,
    }

    #[async_trait]
    impl LLMEngine for OldEngine {
        async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError> {
            self.state.order.lock().push("start");
            self.state.starts.lock().push(worker_id);
            if self.state.start_hangs.load(Ordering::SeqCst) {
                self.state.start_released.notified().await;
            }
            if self.state.start_fails.load(Ordering::SeqCst) {
                return Err(cannot_connect("the engine does not serve yet"));
            }
            Ok(EngineConfig {
                model: MODEL.to_string(),
                served_model_name: Some("served-model".to_string()),
                model_aliases: vec!["alias".to_string()],
                runtime_data: HashMap::from([("fact".to_string(), serde_json::json!(1))]),
                llm: Some(LlmRegistration {
                    context_length: Some(4096),
                    kv_cache_block_size: Some(16),
                    total_kv_blocks: Some(1000),
                    max_num_seqs: Some(8),
                    max_num_batched_tokens: Some(2048),
                    max_gpu_lora_count: Some(2),
                    data_parallel_size: Some(2),
                    data_parallel_start_rank: Some(1),
                    enable_eagle: true,
                    bootstrap_host: Some("10.0.0.1".to_string()),
                    bootstrap_port: Some(9000),
                }),
            })
        }

        async fn generate(
            &self,
            request: PreprocessedRequest,
            ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            self.state.order.lock().push("generate");
            self.state.metadata.lock().push(ctx.metadata().clone());
            let context = ctx.inner_arc();
            self.state.generate_contexts.lock().push(address(&context));
            let tokens = request.stop_conditions.max_tokens.unwrap_or(1);
            self.state.requests.lock().push(request);
            ctx.notify_first_token();
            Ok(async_stream::stream! {
                for id in 1..=tokens {
                    if context.is_stopped() {
                        yield Ok(LLMEngineOutput::cancelled());
                        return;
                    }
                    yield Ok(chunk::token(id));
                }
                yield Ok(LLMEngineOutput::stop());
            }
            .boxed())
        }

        fn is_cleanup_request(&self, _request: &PreprocessedRequest) -> bool {
            self.state.knows_the_release.load(Ordering::SeqCst)
        }

        async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
            self.state.order.lock().push("abort");
            self.state.abort_contexts.lock().push(address(&ctx));
        }

        async fn engine_lost(&self) -> DynamoError {
            self.state.lost.notified().await;
            engine_shutdown("the engine stopped")
        }

        fn readiness(&self) -> Option<watch::Receiver<bool>> {
            self.state.readiness.lock().clone()
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.state.order.lock().push("cleanup");
            self.state.cleanups.fetch_add(1, Ordering::SeqCst);
            if self.state.cleanup_fails.load(Ordering::SeqCst) {
                return Err(engine_shutdown("the cleanup failed"));
            }
            Ok(())
        }

        async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
            self.state.kv_event_asks.fetch_add(1, Ordering::SeqCst);
            if self.state.kv_events_fail.load(Ordering::SeqCst) {
                return Err(cannot_connect("the engine gave no KV event sources"));
            }
            Ok(vec![KvEventSource::Zmq {
                endpoint: "tcp://127.0.0.1:5557".to_string(),
                topic: "kv".to_string(),
                dp_rank: 1,
                image_token_id: None,
                heartbeat_timeout: None,
                idempotent_stores: true,
            }])
        }
    }

    /// A factory that builds one new [`OldEngine`] for each target, with the worker settings
    /// of the target.
    fn factory(state: &Arc<OldState>) -> EngineFactory {
        let state = state.clone();
        Arc::new(
            move |target: FactoryTarget| -> BoxFuture<'static, Result<EngineBuild, DynamoError>> {
                state.targets.lock().push(target.clone());
                let engine: Arc<dyn LLMEngine> = Arc::new(OldEngine {
                    state: state.clone(),
                });
                futures::future::ready(Ok(EngineBuild::one(EngineKind::Llm(engine), target.worker)))
                    .boxed()
            },
        )
    }

    fn plugin(state: &Arc<OldState>) -> LegacyPlugin {
        LegacyPlugin::new([HostKind::Direct, HostKind::Sidecar], factory(state))
    }

    fn target(worker: WorkerConfig) -> EngineTarget {
        EngineTarget::new(URL, HostKind::Sidecar, worker).with_instance_id(42)
    }

    async fn connect(state: &Arc<OldState>, worker: WorkerConfig) -> Box<dyn EngineConnection> {
        plugin(state)
            .connect(&target(worker))
            .await
            .expect("the engine starts")
    }

    async fn connect_error(plugin: &LegacyPlugin, target: &EngineTarget) -> DynamoError {
        plugin
            .connect(target)
            .await
            .err()
            .expect("connect gives an error")
    }

    /// Let the tasks that the bridge started run.
    async fn let_tasks_run() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    fn encode_worker() -> WorkerConfig {
        WorkerConfig {
            disaggregation_mode: DisaggregationMode::Encode,
            ..WorkerConfig::default()
        }
    }

    /// A request that releases an encoder result: the release mark, a handle, and no input.
    fn release_request() -> PreprocessedRequest {
        let mut request = request_with_max_tokens(MODEL, None);
        request.token_ids = Default::default();
        request.extra_args = Some(serde_json::json!({ RELEASE_ENCODER_RESULT: true }));
        request.encoder_result = Some(serde_json::json!({ "handle": "h-1" }));
        assert!(request.is_encoder_result_release());
        request
    }

    #[tokio::test]
    async fn the_plugin_lists_the_hosts_that_it_was_made_for() {
        let state = Arc::new(OldState::default());
        assert_eq!(
            plugin(&state).hosts(),
            [HostKind::Direct, HostKind::Sidecar]
        );
        assert_eq!(
            LegacyPlugin::new([HostKind::Sidecar], factory(&state)).hosts(),
            [HostKind::Sidecar]
        );
    }

    #[tokio::test]
    async fn connect_runs_the_factory_and_then_start() {
        let state = Arc::new(OldState::default());
        let worker = WorkerConfig {
            namespace: "test-namespace".to_string(),
            ..WorkerConfig::default()
        };
        let direct = EngineTarget::new(URL, HostKind::Direct, worker.clone()).with_instance_id(7);

        let connection = plugin(&state).connect(&direct).await.unwrap();

        let targets = state.targets.lock().clone();
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].url, URL);
        assert_eq!(targets[0].host, EngineHost::Direct);
        assert_eq!(targets[0].worker.namespace, "test-namespace");
        assert_eq!(*state.starts.lock(), [7], "start gets the instance id");
        assert_eq!(*state.order.lock(), ["start"]);
        assert_eq!(connection.entries().len(), 1);

        connect(&state, worker).await;
        assert_eq!(state.targets.lock()[1].host, EngineHost::Sidecar);
        assert_eq!(*state.starts.lock(), [7, 42]);
    }

    #[tokio::test]
    async fn the_entry_has_what_start_reported_in_the_worker_settings_of_the_factory() {
        let state = Arc::new(OldState::default());
        let worker = WorkerConfig {
            endpoint: "tokens".to_string(),
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        };

        let entry = connect(&state, worker).await.entries().remove(0);

        assert_eq!(entry.serving.payload(), PayloadKind::Tokens);
        let description = &entry.description;
        assert_eq!(description.model, MODEL);
        assert_eq!(
            description.served_model_name.as_deref(),
            Some("served-model")
        );
        assert_eq!(description.served_name(), Some("served-model"));
        assert_eq!(description.model_aliases, ["alias"]);
        assert_eq!(description.runtime_data["fact"], serde_json::json!(1));
        assert_eq!(description.endpoint_name(), "tokens");
        assert_eq!(description.role(), DisaggregationMode::Prefill);
        assert_eq!(description.shapes, Shapes::ONE_IN_MANY_OUT);
        assert_eq!(description.release, ReleaseRule::None);
        assert!(description.frames.is_none());

        let tokens = description.tokens.as_ref().expect("the token facts");
        assert_eq!(tokens.context_length, Some(4096));
        assert_eq!(tokens.kv_cache_block_size, Some(16));
        assert_eq!(tokens.total_kv_blocks, Some(1000));
        assert_eq!(tokens.max_num_seqs, Some(8));
        assert_eq!(tokens.max_num_batched_tokens, Some(2048));
        assert_eq!(tokens.max_gpu_lora_count, Some(2));
        assert_eq!(tokens.data_parallel_size, Some(2));
        assert_eq!(tokens.data_parallel_start_rank, Some(1));
        assert!(tokens.enable_eagle);
        assert_eq!(tokens.bootstrap_host.as_deref(), Some("10.0.0.1"));
        assert_eq!(tokens.bootstrap_port, Some(9000));

        assert!(entry.readiness.is_none());
        assert!(entry.load.is_none());
        assert!(entry.controls.is_none());
        assert!(entry.canary.is_none());
        assert!(entry.loras.is_none());
    }

    #[tokio::test]
    async fn each_host_accepts_the_connection_of_the_bridge() {
        for host in [HostKind::Direct, HostKind::Sidecar] {
            let state = Arc::new(OldState::default());
            let target = EngineTarget::new(URL, host, WorkerConfig::default());
            let connection = plugin(&state).connect(&target).await.unwrap();

            let accepted = accept(host, connection.entries()).unwrap();
            assert!(accepted.off.is_empty());
            assert_eq!(accepted.served.description.model, MODEL);
        }
    }

    #[tokio::test]
    async fn an_encode_engine_has_the_release_rule_of_an_encoder_result() {
        let state = Arc::new(OldState::default());
        let entry = connect(&state, encode_worker()).await.entries().remove(0);
        assert_eq!(entry.description.release, ReleaseRule::EncoderResult);
    }

    #[tokio::test]
    async fn the_readiness_of_the_engine_is_the_readiness_of_the_entry() {
        let state = Arc::new(OldState::default());
        let (ready, readiness) = watch::channel(false);
        *state.readiness.lock() = Some(readiness);

        let entry = connect(&state, WorkerConfig::default())
            .await
            .entries()
            .remove(0);

        let readiness = entry.readiness.expect("the readiness signal");
        assert!(!*readiness.borrow());
        ready.send(true).unwrap();
        assert!(*readiness.borrow());
    }

    #[tokio::test]
    async fn the_kv_event_sources_of_the_engine_are_the_kv_events_of_the_entry() {
        let state = Arc::new(OldState::default());
        let worker = WorkerConfig::default();
        assert!(worker.enable_kv_routing);

        let entry = connect(&state, worker).await.entries().remove(0);

        assert_eq!(state.kv_event_asks.load(Ordering::SeqCst), 1);
        assert_eq!(entry.kv_events.len(), 1);
        let KvEventSource::Zmq {
            endpoint,
            topic,
            dp_rank,
            idempotent_stores,
            ..
        } = &entry.kv_events[0]
        else {
            panic!("the engine gave a ZMQ source");
        };
        assert_eq!(endpoint, "tcp://127.0.0.1:5557");
        assert_eq!(topic, "kv");
        assert_eq!(*dp_rank, 1);
        assert!(*idempotent_stores);
    }

    #[tokio::test]
    async fn the_kv_event_sources_are_not_asked_when_kv_routing_is_off() {
        let state = Arc::new(OldState::default());
        // An engine whose sources fail would fail the connect, if the bridge asked.
        state.kv_events_fail.store(true, Ordering::SeqCst);
        let worker = WorkerConfig {
            enable_kv_routing: false,
            ..WorkerConfig::default()
        };

        let entry = connect(&state, worker).await.entries().remove(0);

        assert_eq!(state.kv_event_asks.load(Ordering::SeqCst), 0);
        assert!(entry.kv_events.is_empty());
    }

    #[tokio::test]
    async fn an_error_of_the_kv_event_sources_fails_connect_after_cleanup() {
        let state = Arc::new(OldState::default());
        state.kv_events_fail.store(true, Ordering::SeqCst);

        let error = connect_error(&plugin(&state), &target(WorkerConfig::default())).await;

        assert_eq!(error.message(), "the engine gave no KV event sources");
        assert_eq!(*state.order.lock(), ["start", "cleanup"]);
        let_tasks_run().await;
        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_failed_start_runs_cleanup_and_gives_the_error_of_start() {
        let state = Arc::new(OldState::default());
        state.start_fails.store(true, Ordering::SeqCst);

        let error = connect_error(&plugin(&state), &target(WorkerConfig::default())).await;

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        assert_eq!(error.message(), "the engine does not serve yet");
        assert_eq!(*state.order.lock(), ["start", "cleanup"]);
        let_tasks_run().await;
        assert_eq!(
            state.cleanups.load(Ordering::SeqCst),
            1,
            "cleanup runs one time after a failed start"
        );
    }

    #[tokio::test]
    async fn an_error_of_the_factory_is_the_error_of_connect() {
        let state = Arc::new(OldState::default());
        let failing: EngineFactory = Arc::new(|_target| {
            futures::future::ready(Err(cannot_connect("the engine has no listener"))).boxed()
        });
        let plugin = LegacyPlugin::new([HostKind::Sidecar], failing);

        let error = connect_error(&plugin, &target(WorkerConfig::default())).await;

        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        assert_eq!(error.message(), "the engine has no listener");
        assert!(state.starts.lock().is_empty());
    }

    /// The hooks of a started raw engine and action engine. The bridge refuses the engine
    /// before `start`, so each one panics.
    struct NeverStarted;

    #[async_trait]
    impl RawEngine for NeverStarted {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            panic!("the bridge does not start a raw engine");
        }

        async fn generate(
            &self,
            _request: serde_json::Value,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
        {
            panic!("the bridge does not call a raw engine");
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            panic!("the bridge does not clean up a raw engine");
        }
    }

    #[async_trait]
    impl ActionEngine for NeverStarted {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            panic!("the bridge does not start an action engine");
        }

        async fn generate(
            &self,
            _frames: ManyIn<ActionFrame>,
        ) -> Result<ManyOut<ActionResponse>, DynamoError> {
            panic!("the bridge does not call an action engine");
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            panic!("the bridge does not clean up an action engine");
        }
    }

    /// The error of `connect` for a factory that gives `build`.
    async fn refusal(build: impl Fn() -> EngineBuild + Send + Sync + 'static) -> DynamoError {
        let factory: EngineFactory =
            Arc::new(move |_target| futures::future::ready(Ok(build())).boxed());
        let plugin = LegacyPlugin::new([HostKind::Direct, HostKind::Sidecar], factory);
        let error = connect_error(&plugin, &target(WorkerConfig::default())).await;
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "a refused build is a configuration error"
        );
        error
    }

    #[tokio::test]
    async fn a_raw_engine_is_refused_as_not_built() {
        let error = refusal(|| {
            EngineBuild::one(
                EngineKind::Raw(Arc::new(NeverStarted)),
                WorkerConfig::default(),
            )
        })
        .await;
        assert_eq!(
            error.message(),
            "a RawEngine has the JSON payload, which is not built on this branch"
        );
    }

    #[tokio::test]
    async fn an_action_engine_is_refused_as_not_built() {
        let error = refusal(|| {
            EngineBuild::one(
                EngineKind::Action(Arc::new(NeverStarted)),
                WorkerConfig::default(),
            )
        })
        .await;
        assert_eq!(
            error.message(),
            "an ActionEngine has the frames payload, which is not built on this branch"
        );
    }

    #[tokio::test]
    async fn a_build_that_is_not_one_engine_is_refused_as_not_built() {
        let none = refusal(|| EngineBuild::Engines(Vec::new())).await;
        assert_eq!(
            none.message(),
            "a connection with no entries is not built on this branch"
        );

        let node = refusal(|| {
            EngineBuild::Node(Box::new(|_runtime, _shutdown| {
                futures::future::ready(Ok(())).boxed()
            }))
        })
        .await;
        assert_eq!(
            node.message(),
            "a connection with no entries is not built on this branch"
        );

        let two = refusal(|| {
            let engine = || {
                let engine: Arc<dyn LLMEngine> = Arc::new(OldEngine {
                    state: Arc::new(OldState::default()),
                });
                (EngineKind::Llm(engine), WorkerConfig::default())
            };
            EngineBuild::Engines(vec![engine(), engine()])
        })
        .await;
        assert_eq!(
            two.message(),
            "more than one entry for each engine is not built on this branch"
        );
    }

    #[tokio::test]
    async fn a_call_joins_the_request_and_gives_the_stream_of_generate() {
        let state = Arc::new(OldState::default());
        let entry = connect(&state, WorkerConfig::default())
            .await
            .entries()
            .remove(0);
        let serving = tokens_serving(&entry);
        let request = request_with_max_tokens(MODEL, Some(3));
        let before = serde_json::to_value(&request).unwrap();

        let call = token_call(&*serving, request, mock_context())
            .await
            .unwrap();
        let items: Vec<_> = call.stream.collect().await;

        let token_ids: Vec<u32> = items
            .iter()
            .flat_map(|item| item.as_ref().unwrap().token_ids.clone())
            .collect();
        assert_eq!(token_ids, [1, 2, 3]);
        assert_eq!(
            items.last().unwrap().as_ref().unwrap().finish_reason,
            Some(FinishReason::Stop)
        );
        let requests = state.requests.lock();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            serde_json::to_value(&requests[0]).unwrap(),
            before,
            "generate gets the whole request"
        );
    }

    #[tokio::test]
    async fn generate_gets_the_metadata_and_the_first_token_signal_of_the_call() {
        let state = Arc::new(OldState::default());
        let entry = connect(&state, WorkerConfig::default())
            .await
            .entries()
            .remove(0);
        let serving = tokens_serving(&entry);
        let metadata = BTreeMap::from([("traceparent".to_string(), "00-1-2-01".to_string())]);
        let (first_token, mut first_token_seen) = watch::channel(false);
        let ctx = CallContext::with_metadata(mock_context(), Some(first_token), metadata.clone());

        let request = request_with_max_tokens(MODEL, None);
        let _call = token_call_with_context(&*serving, request, ctx)
            .await
            .unwrap();

        assert_eq!(*state.metadata.lock(), [metadata]);
        assert!(
            *first_token_seen.borrow_and_update(),
            "the engine fires the first-token signal of the call"
        );
    }

    #[tokio::test]
    async fn the_abort_of_a_call_is_abort_of_the_engine_with_the_context_of_generate() {
        let state = Arc::new(OldState::default());
        let entry = connect(&state, WorkerConfig::default())
            .await
            .entries()
            .remove(0);
        let serving = tokens_serving(&entry);
        let context = mock_context();

        let request = request_with_max_tokens(MODEL, None);
        let call = token_call(&*serving, request, context.clone())
            .await
            .unwrap();
        assert!(state.abort_contexts.lock().is_empty());

        call.abort().await;

        assert_eq!(*state.generate_contexts.lock(), [address(&context)]);
        assert_eq!(
            *state.abort_contexts.lock(),
            [address(&context)],
            "abort gets the Arc that generate got"
        );
        assert_eq!(*state.order.lock(), ["start", "generate", "abort"]);
    }

    /// The error of a call, or `None` if the call reached `generate`.
    async fn call_error(
        state: &Arc<OldState>,
        worker: WorkerConfig,
        request: PreprocessedRequest,
    ) -> Option<DynamoError> {
        let entry = connect(state, worker).await.entries().remove(0);
        let serving = tokens_serving(&entry);
        token_call(&*serving, request, mock_context()).await.err()
    }

    #[tokio::test]
    async fn an_encode_engine_takes_a_release_request_that_it_knows() {
        let state = Arc::new(OldState::default());
        state.knows_the_release.store(true, Ordering::SeqCst);

        assert!(
            call_error(&state, encode_worker(), release_request())
                .await
                .is_none()
        );
        assert_eq!(state.requests.lock().len(), 1);
    }

    #[tokio::test]
    async fn a_release_request_that_the_engine_does_not_take_is_an_invalid_argument() {
        let refused = |error: Option<DynamoError>| {
            let error = error.expect("the call is refused");
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert_eq!(
                error.message(),
                "unsupported or malformed encoder result release"
            );
        };

        // The engine does not know the release.
        let state = Arc::new(OldState::default());
        refused(call_error(&state, encode_worker(), release_request()).await);

        // The role is not encode.
        state.knows_the_release.store(true, Ordering::SeqCst);
        refused(call_error(&state, WorkerConfig::default(), release_request()).await);

        // The request has the release mark and an input for the model.
        let mut with_input = release_request();
        with_input.token_ids = request_with_max_tokens(MODEL, None).token_ids;
        refused(call_error(&state, encode_worker(), with_input).await);

        assert!(
            state.requests.lock().is_empty(),
            "generate gets no refused request"
        );
    }

    #[tokio::test]
    async fn a_request_with_no_release_mark_does_not_ask_the_engine() {
        let state = Arc::new(OldState::default());
        // `is_cleanup_request` answers false: it is not asked for a normal request.
        let request = request_with_max_tokens(MODEL, None);
        assert!(call_error(&state, encode_worker(), request).await.is_none());
        assert_eq!(state.requests.lock().len(), 1);
    }

    #[tokio::test]
    async fn lost_is_engine_lost() {
        let state = Arc::new(OldState::default());
        let connection = connect(&state, WorkerConfig::default()).await;
        assert!(connection.lost().now_or_never().is_none());

        let lost = tokio::spawn(async move { connection.lost().await });
        let_tasks_run().await;
        assert!(!lost.is_finished());
        state.lost.notify_one();

        let error = lost.await.unwrap();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert_eq!(error.message(), "the engine stopped");
    }

    #[tokio::test]
    async fn close_runs_cleanup_one_time() {
        let state = Arc::new(OldState::default());
        let connection = connect(&state, WorkerConfig::default()).await;
        assert_eq!(state.cleanups.load(Ordering::SeqCst), 0);

        connection.close().await;
        connection.close().await;
        drop(connection);
        let_tasks_run().await;

        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
        assert_eq!(*state.order.lock(), ["start", "cleanup"]);
    }

    #[tokio::test]
    async fn close_returns_when_cleanup_fails() {
        let state = Arc::new(OldState::default());
        state.cleanup_fails.store(true, Ordering::SeqCst);
        let connection = connect(&state, WorkerConfig::default()).await;

        connection.close().await;
        connection.close().await;

        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_connection_that_is_dropped_with_no_close_runs_cleanup() {
        let state = Arc::new(OldState::default());
        let connection = connect(&state, WorkerConfig::default()).await;

        drop(connection);
        let_tasks_run().await;

        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
    }

    /// A host drops `connect` at its time limit and when it stops. `start` of an engine is
    /// not made for that, so it goes on to its end, and `cleanup` runs after it.
    #[tokio::test(start_paused = true)]
    async fn a_connect_that_the_host_drops_lets_start_end_and_then_runs_cleanup() {
        let state = Arc::new(OldState::default());
        state.start_hangs.store(true, Ordering::SeqCst);
        let plugin = plugin(&state);
        let target = target(WorkerConfig::default());

        tokio::select! {
            _ = plugin.connect(&target) => panic!("start hangs"),
            _ = tokio::time::sleep(Duration::from_secs(31)) => {}
        }
        let_tasks_run().await;
        assert_eq!(
            *state.order.lock(),
            ["start"],
            "no cleanup while start runs"
        );

        state.start_released.notify_one();
        let_tasks_run().await;

        assert_eq!(*state.order.lock(), ["start", "cleanup"]);
        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
    }

    /// A provider that takes the parameter `model`, and builds an engine of `state`.
    fn provider(state: &Arc<OldState>) -> EngineProvider {
        let state = state.clone();
        Arc::new(move |parameters: &EngineParameters| {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Parameters {
                #[serde(default)]
                #[allow(dead_code)]
                model: Option<String>,
            }
            parameters
                .deserialize::<Parameters>()
                .map_err(|error| EngineProviderError::new(format!("parameters: {error}")))?;
            Ok(factory(&state))
        })
    }

    #[tokio::test]
    async fn a_provider_checks_the_parameters_and_makes_the_factory_of_each_connect() {
        let state = Arc::new(OldState::default());
        let plugin = LegacyPlugin::from_provider([HostKind::Direct], provider(&state));
        assert_eq!(plugin.hosts(), [HostKind::Direct]);
        let good = EngineParameters::from_json(r#"{"model": "m"}"#).unwrap();
        let bad = EngineParameters::from_json(r#"{"unknown": 1}"#).unwrap();

        assert!(plugin.validate(&good).is_ok());
        let refused = plugin.validate(&bad).unwrap_err().to_string();
        assert!(refused.starts_with("parameters: "), "{refused}");
        assert!(state.targets.lock().is_empty(), "validate builds no engine");

        let direct = EngineTarget::new(URL, HostKind::Direct, WorkerConfig::default());
        let connection = plugin
            .connect(&direct.clone().with_parameters(good))
            .await
            .unwrap();
        assert_eq!(connection.entries().len(), 1);

        let error = connect_error(&plugin, &direct.with_parameters(bad)).await;
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "a wrong parameter is a configuration error"
        );
        assert!(error.message().starts_with("parameters: "), "{error}");
        assert_eq!(state.starts.lock().len(), 1);
    }

    // The registry holds a plugin over the provider. A host that resolves the engine type
    // gets the check of the provider, and its `connect` runs the factory of the provider.
    #[tokio::test]
    async fn the_registry_makes_a_plugin_from_a_provider() {
        use crate::plugins::host::EnginePluginRegistryHostExt;

        let state = Arc::new(OldState::default());
        let mut registry = EnginePluginRegistry::default();
        registry
            .register_legacy("old", &[EngineHost::Direct], provider(&state))
            .unwrap();
        assert_eq!(registry.hosts("old"), Some(&[HostKind::Direct][..]));

        let good = EngineParameters::from_json(r#"{"model": "m"}"#).unwrap();
        let Ok(plugin) = registry.resolve(HostKind::Direct, "old", &good) else {
            panic!("the provider takes the parameters");
        };
        assert!(state.targets.lock().is_empty(), "resolve builds no engine");
        let target = EngineTarget::new(URL, HostKind::Direct, WorkerConfig::default());
        let connection = plugin.connect(&target.with_parameters(good)).await.unwrap();
        assert_eq!(connection.entries().len(), 1);
        assert_eq!(state.targets.lock()[0].url, URL);

        let bad = EngineParameters::from_json(r#"{"unknown": 1}"#).unwrap();
        let Err(refused) = registry.resolve(HostKind::Direct, "old", &bad) else {
            panic!("the provider refuses the parameters");
        };
        assert!(
            refused
                .to_string()
                .starts_with(r#"invalid parameters for engine type "old": parameters: "#),
            "{refused}"
        );
        let Err(unsupported) =
            registry.resolve(HostKind::Sidecar, "old", &EngineParameters::empty())
        else {
            panic!("the engine type is registered for the direct host only");
        };
        assert_eq!(
            unsupported.to_string(),
            r#"engine type "old" is not supported in sidecar mode; it supports: direct"#
        );
    }

    // An engine crate with a provider calls `register` with the hosts and the provider. The
    // rules of the registry hold for it: an empty name, no hosts, a name that is registered.
    #[test]
    fn a_provider_registers_under_the_rules_of_the_registry() {
        let state = Arc::new(OldState::default());
        let mut registry = EnginePluginRegistry::default();
        let both = [EngineHost::Direct, EngineHost::Sidecar];
        assert!(matches!(
            registry.register("", &both, provider(&state)),
            Err(EnginePluginRegistryError::EmptyName)
        ));
        assert!(matches!(
            registry.register("nowhere", &[], provider(&state)),
            Err(EnginePluginRegistryError::NoHosts { .. })
        ));
        registry.register("old", &both, provider(&state)).unwrap();
        assert_eq!(registry.hosts("old"), Some(&both[..]));
        assert!(matches!(
            registry.register_legacy("old", &both, provider(&state)),
            Err(EnginePluginRegistryError::Duplicate { name }) if name == "old"
        ));
        assert_eq!(registry.engine_types().collect::<Vec<_>>(), ["old"]);
    }

    #[tokio::test]
    async fn a_factory_plugin_accepts_each_parameter() {
        let state = Arc::new(OldState::default());
        let parameters = EngineParameters::from_json(r#"{"unknown": 1}"#).unwrap();
        assert!(plugin(&state).validate(&parameters).is_ok());
    }

    #[tokio::test]
    async fn the_bridge_satisfies_the_conformance_of_a_plugin() {
        for host in [HostKind::Direct, HostKind::Sidecar] {
            let state = Arc::new(OldState::default());
            let target = EngineTarget::new(URL, host, WorkerConfig::default());

            run_plugin_conformance(&plugin(&state), &target, ConformanceMode::Token)
                .await
                .expect("conformance");

            assert_eq!(state.starts.lock().len(), 2, "one start for each connect");
            assert_eq!(state.cleanups.load(Ordering::SeqCst), 2);
            assert_eq!(state.abort_contexts.lock().len(), 1);
        }
    }
}
