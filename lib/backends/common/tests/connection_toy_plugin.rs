// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A whole engine plugin for the tokens payload, written as a crate outside writes it: only
//! with the public names of `dynamo_backend_common`. The tests play the host. They run the
//! whole path of the connection interface with no worker and no frontend.

/// The toy plugin: all the code that the author of an engine plugin writes.
///
/// The toy engine gives each token ID of the prompt back as one chunk. Two token IDs are
/// commands: at [`HOLD`] the engine holds the call open until its abort, and at [`FAIL`] it
/// fails the call. The engine "runs" until `engine_died` is cancelled. The plugin counts each
/// client that it closes in `closed_clients`.
mod toy {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use dynamo_backend_common::connection::{
        CallContext, Description, EngineConnection, EnginePlugin, EngineTarget, Entry, EntryList,
        EntryServing, HostKind, ItemStream, ReplyStream, Serving, Shapes, TokenHead, TokenInput,
        Tokens,
    };
    use dynamo_backend_common::error::{cannot_connect, engine_shutdown, stream_incomplete};
    use dynamo_backend_common::{DynamoError, LLMEngineOutput, chunk};
    use futures::StreamExt;
    use parking_lot::Mutex;
    use tokio_util::sync::CancellationToken;

    pub const HOLD: u32 = 1000;
    pub const FAIL: u32 = 1001;

    #[derive(Default)]
    pub struct ToyPlugin {
        pub engine_died: CancellationToken,
        pub closed_clients: Arc<AtomicUsize>,
    }

    /// The client of the toy engine. Its `Drop` closes it.
    struct ToyClient {
        closed_clients: Arc<AtomicUsize>,
    }

    impl Drop for ToyClient {
        fn drop(&mut self) {
            self.closed_clients.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl EnginePlugin for ToyPlugin {
        fn hosts(&self) -> &[HostKind] {
            &[HostKind::Direct, HostKind::Sidecar]
        }

        async fn connect(
            &self,
            target: &EngineTarget,
        ) -> Result<Box<dyn EngineConnection>, DynamoError> {
            if self.engine_died.is_cancelled() {
                return Err(cannot_connect(format!("no engine at {}", target.url())));
            }
            let mut description = Description::new("toy-model", target.worker.clone());
            description.shapes = Shapes::ONE_IN_MANY_OUT;
            let entry = Entry::new(description, EntryServing::Tokens(Arc::new(ToyServing)));
            let client = ToyClient {
                closed_clients: self.closed_clients.clone(),
            };
            Ok(Box::new(ToyConnection {
                entries: EntryList::new(vec![entry]),
                engine_died: self.engine_died.clone(),
                client: Mutex::new(Some(client)),
            }))
        }
    }

    struct ToyConnection {
        entries: EntryList,
        engine_died: CancellationToken,
        // Only the connection owns the client. So a connection that the host drops with no
        // `close` closes the client too.
        client: Mutex<Option<ToyClient>>,
    }

    #[async_trait]
    impl EngineConnection for ToyConnection {
        fn entries(&self) -> Vec<Entry> {
            self.entries.take()
        }

        async fn lost(&self) -> DynamoError {
            self.engine_died.cancelled().await;
            engine_shutdown("the toy engine died")
        }

        async fn close(&self) {
            // The first call closes the client. A second call finds none.
            drop(self.client.lock().take());
        }
    }

    struct ToyServing;

    #[async_trait]
    impl Serving<Tokens> for ToyServing {
        async fn call(
            &self,
            head: TokenHead,
            mut input: ItemStream<TokenInput>,
            ctx: CallContext,
        ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
            let request = head.join_first(&mut input).await?;
            let aborted = CancellationToken::new();
            let abort = aborted.clone();
            ctx.on_abort(move || {
                let abort = abort.clone();
                async move { abort.cancel() }
            });
            let reply = async_stream::stream! {
                for &token in request.token_ids.iter() {
                    // Read the cancel between two chunks.
                    if ctx.is_stopped() {
                        yield Ok(LLMEngineOutput::cancelled());
                        return;
                    }
                    match token {
                        HOLD => {
                            tokio::select! {
                                _ = aborted.cancelled() => {}
                                _ = ctx.stopped() => {}
                            }
                            yield Ok(LLMEngineOutput::cancelled());
                            return;
                        }
                        FAIL => {
                            yield Err(stream_incomplete("the toy engine failed"));
                            return;
                        }
                        token => yield Ok(chunk::token(token)),
                    }
                }
                yield Ok(LLMEngineOutput::stop());
            };
            Ok(((), reply.boxed()))
        }
    }
}

// The host. From here on the code is what a host does with a plugin.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use dynamo_backend_common::connection::{
    CallContext, EngineConnection, EngineParameters, EnginePlugin, EngineTarget, EntryServing,
    HostKind, ItemStream, PayloadKind, Serving, Shapes, TokenHead, TokenInput, Tokens,
};
use dynamo_backend_common::{
    BackendError, ErrorType, FinishReason, OutputOptions, PreprocessedRequest, SamplingOptions,
    StopConditions, WorkerConfig,
};
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::Context;
use futures::StreamExt;

use toy::{FAIL, HOLD, ToyPlugin};

fn target() -> EngineTarget {
    let worker = WorkerConfig {
        endpoint: "toy-endpoint".to_string(),
        ..WorkerConfig::default()
    };
    EngineTarget::new("http://toy-engine:9000", HostKind::Direct, worker).with_instance_id(7)
}

/// Connect and take the serving object of the one entry, as a host does.
async fn connect(plugin: &ToyPlugin) -> (Box<dyn EngineConnection>, Arc<dyn Serving<Tokens>>) {
    let connection = plugin
        .connect(&target())
        .await
        .expect("the toy engine serves");
    let entry = connection.entries().remove(0);
    let EntryServing::Tokens(serving) = entry.serving else {
        panic!("the toy entry has the tokens payload");
    };
    (connection, serving)
}

fn request(token_ids: Vec<u32>) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model("toy-model".to_string())
        .token_ids(token_ids)
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .expect("build request")
}

fn context() -> CallContext {
    CallContext::new(Context::new(()).context(), None)
}

fn one(input: TokenInput) -> ItemStream<TokenInput> {
    futures::stream::iter([input]).boxed()
}

#[tokio::test]
async fn a_host_reads_the_hosts_and_checks_the_parameters_before_connect() {
    let plugin: Arc<dyn EnginePlugin> = Arc::new(ToyPlugin::default());
    assert_eq!(plugin.hosts(), [HostKind::Direct, HostKind::Sidecar]);
    // The toy has no `validate`: the default accepts the parameters.
    assert!(plugin.validate(&EngineParameters::empty()).is_ok());
}

#[tokio::test]
async fn connect_gives_a_connection_whose_entries_are_taken_one_time() {
    let plugin = ToyPlugin::default();
    let connection = plugin
        .connect(&target())
        .await
        .expect("the toy engine serves");

    let mut entries = connection.entries();
    assert_eq!(entries.len(), 1);
    assert!(connection.entries().is_empty());

    let entry = entries.remove(0);
    assert_eq!(entry.description.model, "toy-model");
    assert_eq!(entry.description.endpoint_name(), "toy-endpoint");
    assert_eq!(entry.description.shapes, Shapes::ONE_IN_MANY_OUT);
    assert_eq!(entry.serving.payload(), PayloadKind::Tokens);
    assert!(entry.readiness.is_none());
    assert!(entry.loras.is_none());
    assert!(entry.kv_events.is_empty());
    assert!(entry.load.is_none());
    assert!(entry.controls.is_none());
    assert!(entry.canary.is_none());
}

#[tokio::test]
async fn a_token_call_gives_the_reply_head_and_a_stream_of_chunks() {
    let (_connection, serving) = connect(&ToyPlugin::default()).await;

    // The host splits the request. The plugin joins it and reads the token IDs.
    let (head, input) = TokenHead::split(request(vec![11, 12, 13]));
    assert!(head.request().token_ids.is_empty());
    assert_eq!(*input.token_ids, vec![11, 12, 13]);

    let ((), reply) = serving
        .call(head, one(input), context())
        .await
        .expect("the engine takes the call");

    let chunks: Vec<_> = reply.map(|item| item.expect("a chunk")).collect().await;
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0].token_ids, vec![11]);
    assert_eq!(chunks[1].token_ids, vec![12]);
    assert_eq!(chunks[2].token_ids, vec![13]);
    assert!(chunks[..3].iter().all(|c| c.finish_reason.is_none()));
    assert_eq!(chunks[3].finish_reason, Some(FinishReason::Stop));
}

#[tokio::test]
async fn a_call_with_no_item_in_is_refused_before_the_first_item_out() {
    let (_connection, serving) = connect(&ToyPlugin::default()).await;
    let (head, _input) = TokenHead::split(request(vec![11]));

    let Err(error) = serving
        .call(head, futures::stream::empty().boxed(), context())
        .await
    else {
        panic!("the plugin refuses a call with no item in");
    };
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
}

#[tokio::test]
async fn a_call_ends_with_the_error_item_of_the_plugin() {
    let (_connection, serving) = connect(&ToyPlugin::default()).await;
    let (head, input) = TokenHead::split(request(vec![11, FAIL, 13]));

    let ((), mut reply) = serving
        .call(head, one(input), context())
        .await
        .expect("the engine takes the call");

    assert_eq!(reply.next().await.unwrap().unwrap().token_ids, vec![11]);
    let error = reply.next().await.unwrap().unwrap_err();
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::StreamIncomplete)
    );
    // The error item is the last item.
    assert!(reply.next().await.is_none());
}

#[tokio::test]
async fn the_host_runs_the_abort_of_the_plugin_and_the_stream_ends() {
    let (_connection, serving) = connect(&ToyPlugin::default()).await;
    let (head, input) = TokenHead::split(request(vec![11, HOLD, 13]));

    // The host keeps the slot. The context goes to the plugin.
    let ctx = context();
    let slot = ctx.abort_slot();
    assert!(!slot.is_set());
    let ((), mut reply) = serving
        .call(head, one(input), ctx)
        .await
        .expect("the engine takes the call");
    assert!(slot.is_set());

    assert_eq!(reply.next().await.unwrap().unwrap().token_ids, vec![11]);
    // The engine holds the call open: no item comes.
    assert!(futures::poll!(reply.next()).is_pending());

    slot.run().await;

    let last = reply.next().await.unwrap().unwrap();
    assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
    assert!(last.token_ids.is_empty());
    assert!(reply.next().await.is_none());
}

#[tokio::test]
async fn a_cancel_of_the_context_ends_the_stream() {
    let (_connection, serving) = connect(&ToyPlugin::default()).await;
    let (head, input) = TokenHead::split(request(vec![HOLD]));

    // The host keeps the runtime context of the request and cancels it.
    let runtime_context = Context::new(()).context();
    let ctx = CallContext::new(runtime_context.clone(), None);
    assert_eq!(ctx.id(), runtime_context.id());
    let ((), mut reply) = serving
        .call(head, one(input), ctx)
        .await
        .expect("the engine takes the call");
    assert!(futures::poll!(reply.next()).is_pending());

    runtime_context.stop_generating();

    let last = reply.next().await.unwrap().unwrap();
    assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
    assert!(reply.next().await.is_none());
}

#[tokio::test]
async fn a_cancel_between_two_chunks_ends_the_stream_with_the_cancelled_chunk() {
    let (_connection, serving) = connect(&ToyPlugin::default()).await;

    // The cancel comes after `call` returns and before the host reads the first chunk.
    let (head, input) = TokenHead::split(request(vec![11, 12, 13]));
    let runtime_context = Context::new(()).context();
    let ((), reply) = serving
        .call(
            head,
            one(input),
            CallContext::new(runtime_context.clone(), None),
        )
        .await
        .expect("the engine takes the call");
    runtime_context.stop_generating();
    let chunks: Vec<_> = reply.map(|item| item.expect("a chunk")).collect().await;
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].finish_reason, Some(FinishReason::Cancelled));
    assert!(chunks[0].token_ids.is_empty());

    // The cancel comes after the first chunk.
    let (head, input) = TokenHead::split(request(vec![11, 12, 13]));
    let runtime_context = Context::new(()).context();
    let ((), mut reply) = serving
        .call(
            head,
            one(input),
            CallContext::new(runtime_context.clone(), None),
        )
        .await
        .expect("the engine takes the call");
    assert_eq!(reply.next().await.unwrap().unwrap().token_ids, vec![11]);
    runtime_context.stop_generating();
    let last = reply.next().await.unwrap().unwrap();
    assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
    assert!(last.token_ids.is_empty());
    assert!(reply.next().await.is_none());
}

#[tokio::test]
async fn lost_is_pending_until_the_engine_dies() {
    let plugin = ToyPlugin::default();
    let (connection, _serving) = connect(&plugin).await;

    let mut lost = connection.lost();
    assert!(futures::poll!(&mut lost).is_pending());

    plugin.engine_died.cancel();

    let error = lost.await;
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::EngineShutdown)
    );
}

#[tokio::test]
async fn the_host_closes_two_times_and_the_next_connect_gives_an_error() {
    let plugin = ToyPlugin::default();
    let (connection, _serving) = connect(&plugin).await;
    plugin.engine_died.cancel();
    connection.lost().await;

    // After a loss the host closes the connection: the plugin closes its client.
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 0);
    connection.close().await;
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 1);
    // A second close does nothing.
    connection.close().await;
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 1);
    // The drop of a closed connection closes nothing more.
    drop(connection);
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 1);

    // The engine does not serve: the next connect gives an error with a class.
    let Err(error) = plugin.connect(&target()).await else {
        panic!("connect to a dead engine gives an error");
    };
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::CannotConnect)
    );
    assert!(error.to_string().contains("http://toy-engine:9000"));
}

#[tokio::test]
async fn a_connection_that_the_host_drops_with_no_close_closes_its_client() {
    let plugin = ToyPlugin::default();
    let (connection, serving) = connect(&plugin).await;
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 0);

    // The host still has the serving object of the entry. The client goes with the connection.
    drop(connection);
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 1);
    drop(serving);
    assert_eq!(plugin.closed_clients.load(Ordering::SeqCst), 1);
}
