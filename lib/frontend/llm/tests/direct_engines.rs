// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend integration tests for hosting engines directly in the frontend
//! (`dynamo_backend_common::direct` wired to `ModelManager` and `ModelWatcher`).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::connection::{EngineParameters, HostKind, TokenDescription};
use dynamo_backend_common::direct::{
    DirectDispatch, DirectEngineOptions, DirectEngineSpec, instance_id_for_url,
    serve_direct_engines_with_shutdown_drain,
};
use dynamo_backend_common::error::engine_shutdown;
use dynamo_backend_common::plugins::EnginePluginRegistry;
use dynamo_backend_common::plugins::host::EnginePluginRegistryHostExt;
use dynamo_backend_common::testing::{FakeEntry, FakePlugin, fake_plugin_by_address};
use dynamo_backend_common::{LLMEngineOutput, PreprocessedRequest, WorkerConfig};
use dynamo_discovery::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, OpenAIChatCompletionsStreamingEngine,
};
use dynamo_discovery::{ModelManager, ModelWatcher};
use dynamo_metrics::request::Metrics;
use dynamo_model_card::router_config::RouterConfig;
use dynamo_runtime::discovery::DiscoveryQuery;
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::pipeline::Context;
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use dynamo_runtime::{DistributedRuntime, Runtime};
use futures::StreamExt;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/sample-models/mock-llama-3.1-8b-instruct"
);
// Dialed on loopback, so the loopback KV publisher one test gives `A` is
// subscribed to as it is reported.
const A: &str = "http://127.0.0.1:30001";
const B: &str = "http://127.0.0.1:30002";
/// How long the hosted engines keep serving after shutdown, unless a test
/// asks for longer.
const SHUTDOWN_DRAIN: Duration = Duration::from_millis(200);
/// Tokens per KV block, as the engines report it.
const BLOCK_SIZE: usize = 16;

/// One listed engine: a fake plugin whose connection has one tokens entry for the model of
/// the tests. It answers every request with one token for each token that the request asks
/// for. `kv_events` is the ZMQ KV-event publisher that the entry names, if any.
fn engine(kv_events: Option<String>) -> FakePlugin {
    let entry = FakeEntry::tokens().describe(|description| {
        description.model = MODEL.to_string();
        description.served_model_name = Some("direct-test-model".to_string());
        description.tokens = Some(TokenDescription {
            kv_cache_block_size: Some(BLOCK_SIZE as u32),
            context_length: Some(4096),
            ..TokenDescription::default()
        });
    });
    let entry = match kv_events {
        Some(endpoint) => entry.with_zmq_kv_events(endpoint, 0),
        None => entry,
    };
    FakePlugin::new().with_entries([entry])
}

/// A frontend serving engines `A` and `B` directly, built the way the HTTP
/// frontend builds a dynamic one.
struct Frontend {
    drt: DistributedRuntime,
    namespace: String,
    /// What the test controls about each listed engine, and what the engine counted.
    engines: HashMap<&'static str, FakePlugin>,
    dispatch: Arc<DirectDispatch>,
    chat: OpenAIChatCompletionsStreamingEngine,
    model: String,
}

impl Frontend {
    async fn start(namespace: &str, migration_limit: u32) -> Self {
        Self::start_with(
            namespace,
            migration_limit,
            RouterConfig::default(),
            None,
            true,
            SHUTDOWN_DRAIN,
        )
        .await
    }

    /// `a_kv_events` is the KV-event publisher engine `A` advertises; `B`
    /// advertises none. `a_up` is whether `A` serves at startup; `B` does.
    /// `shutdown_drain` is how long the engines keep serving after shutdown.
    async fn start_with(
        namespace: &str,
        migration_limit: u32,
        router_config: RouterConfig,
        a_kv_events: Option<String>,
        a_up: bool,
        shutdown_drain: Duration,
    ) -> Self {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let engines: HashMap<&'static str, FakePlugin> = [A, B]
            .into_iter()
            .map(|url| {
                let fake = engine((url == A).then(|| a_kv_events.clone()).flatten());
                fake.set_up(url == B || a_up);
                (url, fake)
            })
            .collect();
        // The engines are a registered plugin, resolved through the registry the frontend
        // resolves `--direct-backend` from.
        let mut registry = EnginePluginRegistry::default();
        registry
            .register_plugin("fake", fake_plugin_by_address(engines.clone()))
            .unwrap();
        let plugin = registry
            .resolve(HostKind::Direct, "fake", &EngineParameters::empty())
            .unwrap();
        let specs = [A, B]
            .map(|url| DirectEngineSpec {
                url: url.to_string(),
            })
            .to_vec();
        let dispatch = serve_direct_engines_with_shutdown_drain(
            &drt,
            specs,
            plugin,
            "fake",
            EngineParameters::empty(),
            DirectEngineOptions {
                namespace: namespace.to_string(),
                model_path: None,
            },
            shutdown_drain,
        )
        .await
        .unwrap();

        let manager = Arc::new(ModelManager::new());
        let watcher = Arc::new(ModelWatcher::new(
            drt.clone(),
            manager.clone(),
            router_config,
            migration_limit,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        ));
        let filter = NamespaceFilter::Exact(namespace.to_string());
        let models = drt
            .discovery()
            .list_and_watch(filter.model_query(), Some(drt.primary_token()))
            .await
            .unwrap();
        tokio::spawn(watcher.clone().watch(models, filter));
        let model = tokio::time::timeout(Duration::from_secs(30), watcher.wait_for_chat_model())
            .await
            .expect("the hosted engines' model must be served");
        let chat = manager.get_chat_completions_engine(&model).unwrap();
        // Each engine is connected as a target of the direct host.
        for (url, fake) in &engines {
            let target = fake
                .last_target()
                .expect("the host connects to each engine");
            assert_eq!(target.host, HostKind::Direct);
            assert_eq!(target.url(), *url);
        }
        Self {
            drt,
            namespace: namespace.to_string(),
            engines,
            dispatch,
            chat,
            model,
        }
    }

    fn served(&self, url: &str) -> usize {
        self.engines[url].served()
    }

    /// One chat request; `true` when it completed without an error.
    async fn chat(&self) -> bool {
        self.chat_with(serde_json::json!([{"role": "user", "content": "hello"}]))
            .await
    }

    async fn chat_with(&self, messages: serde_json::Value) -> bool {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": 4,
            "stream": true,
        }))
        .unwrap();
        match self.chat.generate(Context::new(request)).await {
            Ok(stream) => {
                let items: Vec<_> = stream.collect().await;
                !items.is_empty() && items.iter().all(|item| item.err().is_none())
            }
            Err(_) => false,
        }
    }

    /// Send requests until `done` holds, tolerating requests that race a
    /// membership change.
    async fn chat_until(&self, done: impl Fn(&Self) -> bool) {
        tokio::time::timeout(Duration::from_secs(30), async {
            while !done(self) {
                self.chat().await;
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("routing did not reach the expected state");
    }

    /// Make the next request wait on the engine that gets it, until the host ends it or
    /// the test releases it.
    fn hold_next(&self) {
        for engine in self.engines.values() {
            engine.hold_calls();
        }
    }

    /// The engine that holds the request `hold_next` asked for. The other engine holds no
    /// request after it.
    async fn holding(&self) -> FakePlugin {
        let url = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Some(url) = [A, B].into_iter().find(|url| self.engines[url].held() > 0) {
                    return url;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("an engine must hold the request");
        for (other, engine) in &self.engines {
            if *other != url {
                engine.release_calls();
            }
        }
        self.engines[url].clone()
    }

    async fn listed(&self, url: &str) -> bool {
        let config = WorkerConfig::default();
        let query = DiscoveryQuery::Endpoint {
            namespace: self.namespace.clone(),
            component: config.component,
            endpoint: config.endpoint,
        };
        self.drt
            .discovery()
            .list(query)
            .await
            .unwrap()
            .iter()
            .any(|instance| instance.instance_id() == instance_id_for_url(url))
    }
}

#[tokio::test]
async fn routes_to_hosted_engines_and_follows_their_loss_and_return() {
    let frontend = Frontend::start("direct-membership", 0).await;
    assert_eq!(frontend.model, "direct-test-model");
    assert!(
        frontend
            .drt
            .direct_dispatch::<PreprocessedRequest, Annotated<LLMEngineOutput>>()
            .is_some()
    );

    // Round robin reaches both engines through the in-process final hop.
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;
    assert!(frontend.chat().await);

    // A lost engine leaves discovery and stops receiving requests.
    let a = frontend.engines[A].clone();
    a.set_up(false);
    a.lose(engine_shutdown("engine stopped"));
    tokio::time::timeout(Duration::from_secs(10), async {
        while frontend.listed(A).await {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the lost engine must leave discovery");
    let (a_before, b_before) = (frontend.served(A), frontend.served(B));
    frontend.chat_until(|f| f.served(B) >= b_before + 4).await;
    assert_eq!(frontend.served(A), a_before);

    // Once it serves again it is connected, registered and routed to again.
    a.set_up(true);
    frontend.chat_until(|f| f.served(A) > a_before).await;
    assert!(frontend.listed(A).await);

    // Shutdown releases both engines, once they have served through the
    // drain, before the dispatch reports stopped.
    let closes = |url: &str| frontend.engines[url].closes();
    let (a_closes, b_closes) = (closes(A), closes(B));
    frontend.drt.primary_token().cancel();
    tokio::time::timeout(Duration::from_secs(10), frontend.dispatch.stopped())
        .await
        .expect("shutdown must release every engine");
    assert_eq!((closes(A), closes(B)), (a_closes + 1, b_closes + 1));
}

#[tokio::test]
async fn shutdown_cancels_the_connect_to_an_engine_that_was_lost() {
    let frontend = Frontend::start("direct-reconnect-shutdown", 0).await;
    let a = frontend.engines[A].clone();
    let connects = a.connects();
    a.hang_connect();
    a.lose(engine_shutdown("engine stopped"));
    tokio::time::timeout(Duration::from_secs(10), async {
        while a.connects() == connects {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the lost engine must be connected again");

    // A shutdown cancels the `connect` that still runs: the host drops it and
    // stops. No connection came from it, so the host calls no `close` for it.
    let closes = a.closes();
    assert_eq!(a.dropped_connects(), 0);
    frontend.drt.primary_token().cancel();
    tokio::time::timeout(Duration::from_secs(10), frontend.dispatch.stopped())
        .await
        .expect("shutdown must cancel a connect still running");
    assert_eq!(a.dropped_connects(), 1);
    assert_eq!(a.closes(), closes);
}

#[tokio::test]
async fn an_engine_down_at_startup_is_probed_until_it_serves() {
    // Startup returns while `A` is down; `B` serves meanwhile.
    let frontend = Frontend::start_with(
        "direct-startup-down",
        0,
        RouterConfig::default(),
        None,
        false,
        SHUTDOWN_DRAIN,
    )
    .await;
    let a = frontend.engines[A].clone();
    frontend.chat_until(|f| f.served(B) >= 4).await;
    assert_eq!(frontend.served(A), 0);
    assert!(!frontend.listed(A).await);
    assert!(a.connects() >= 1);

    // Once `A` serves, the next connect registers it and it is routed to.
    a.set_up(true);
    frontend.chat_until(|f| f.served(A) > 0).await;
    assert!(frontend.listed(A).await);
}

#[tokio::test]
async fn a_request_its_lost_engine_cancels_during_cleanup_migrates() {
    let frontend = Frontend::start("direct-cleanup", 3).await;
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;

    // The next request waits on its engine; that engine is then lost, and
    // the host ends the request while the client waits.
    frontend.hold_next();
    let before = frontend.served(A) + frontend.served(B);
    let (completed, ()) = tokio::join!(frontend.chat(), async {
        let engine = frontend.holding().await;
        engine.set_up(false);
        engine.lose(engine_shutdown("engine stopped"));
    });
    assert!(completed, "the request must complete on the other engine");
    assert_eq!(frontend.served(A) + frontend.served(B), before + 1);
}

#[tokio::test]
async fn shutdown_lets_a_request_in_flight_finish_before_releasing_its_engine() {
    // The drain outlasts the test, which waits only for the request.
    let frontend = Frontend::start_with(
        "direct-drain",
        0,
        RouterConfig::default(),
        None,
        true,
        Duration::from_secs(60),
    )
    .await;
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;

    // Shutdown starts while a request is in flight. Its engine is not
    // released, which would end the request, and the request finishes.
    frontend.hold_next();
    let (completed, ()) = tokio::join!(frontend.chat(), async {
        let engine = frontend.holding().await;
        let closes = engine.closes();
        frontend.drt.primary_token().cancel();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            engine.closes(),
            closes,
            "the engine must keep serving while the frontend drains"
        );
        engine.release_calls();
    });
    assert!(completed, "a request in flight at shutdown must finish");
}

#[tokio::test]
async fn kv_routing_scores_published_blocks_and_reaches_engines_without_publishers() {
    // `A` publishes its KV events on this socket; `B` advertises none.
    let context = zmq::Context::new();
    let publisher = context.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    let kv_events = publisher.get_last_endpoint().unwrap().unwrap();
    let router_config = RouterConfig {
        router_mode: dynamo_runtime::pipeline::RouterMode::KV,
        ..RouterConfig::default()
    };
    let frontend = Frontend::start_with(
        "direct-kv",
        0,
        router_config,
        Some(kv_events),
        true,
        SHUTDOWN_DRAIN,
    )
    .await;
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;

    // The sample tokenizer knows only its special tokens, and message
    // text that spells one is encoded as ordinary text. The chat template
    // writes three of them around each message: eleven messages fill two
    // KV blocks.
    let prompt = serde_json::Value::from(
        (0..11)
            .map(|turn| {
                let role = if turn % 2 == 0 { "user" } else { "assistant" };
                serde_json::json!({"role": role, "content": "hello"})
            })
            .collect::<Vec<_>>(),
    );
    let a = frontend.engines[A].clone();
    tokio::time::timeout(Duration::from_secs(30), async {
        while a.last_token_ids().len() < 2 * BLOCK_SIZE {
            frontend.chat_with(prompt.clone()).await;
        }
    })
    .await
    .expect("the prompt must reach `A`");
    let tokens = a.last_token_ids();
    let blocks = tokens.len() / BLOCK_SIZE;

    // `A` reports the prompt's blocks as stored, in vLLM's event format.
    // The router has subscribed to `A`'s publisher, so it indexes them and
    // routes the prompt to `A` with those blocks as its overlap.
    let stored = (
        "BlockStored",
        (0..blocks as u64).collect::<Vec<_>>(),
        Option::<u64>::None,
        tokens[..blocks * BLOCK_SIZE].to_vec(),
        BLOCK_SIZE,
        Option::<u64>::None,
        "GPU",
    );
    let batch = rmp_serde::to_vec(&(0.0_f64, vec![stored], Some(0_i32))).unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        while a.largest_cached_tokens() == 0 {
            // A subscriber misses what is published before it connects;
            // it applies sequence 0 once.
            publisher
                .send_multipart([Vec::new(), 0_u64.to_be_bytes().to_vec(), batch.clone()], 0)
                .unwrap();
            frontend.chat_with(prompt.clone()).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the router must score the blocks `A` published");
    assert_eq!(a.largest_cached_tokens(), blocks * BLOCK_SIZE);
    assert_eq!(frontend.engines[B].largest_cached_tokens(), 0);
}
