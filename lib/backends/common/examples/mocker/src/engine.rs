// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mocker backend — wraps `dynamo-mocker`'s scheduler core in an engine
//! plugin of the connection interface of `dynamo-backend-common`.
//!
//! The engine is in this process. [`MockerPlugin::connect`] starts one
//! scheduler and gives a connection with one tokens entry. The connection
//! owns the scheduler: `close`, or the drop of the connection, stops it.
//!
//! A single scheduler drives every in-flight request: each forward
//! pass emits one token per active sequence, paced by the mocker's
//! performance model. That scheduling contract is full-fidelity — a
//! real engine behaves the same way from the framework's perspective
//! — which makes this example a good stand-in for AIPerf / pipeline
//! load tests.
//!
//! What is *not* modelled here: KV-event publishing, forward-pass
//! metrics, disaggregated-serving bootstrap. Those live in
//! `lib/mocker/engine/src/lib.rs` (`dynamo-mocker-engine`). Use the
//! planner/router-facing mocker if you need the event plane.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use dashmap::DashMap;
use dynamo_backend_common::CommonArgs;
use dynamo_backend_common::connection::{
    CallContext, Description, EngineConnection, EnginePlugin, EngineTarget, Entry, EntryList,
    EntryServing, HostKind, ItemStream, KvEventSource, ReplyStream, Serving, Shapes,
    TokenDescription, TokenHead, TokenInput, Tokens,
};
use dynamo_backend_common::error::{engine_shutdown, invalid_argument};
use dynamo_backend_common::{
    DisaggregationMode, DynamoError, LLMEngineOutput, LLMEngineOutputExt, TopLogprob, WorkerConfig,
    chunk, usage,
};
use dynamo_mocker::common::protocols::{
    DirectRequest, EngineType, FpmPublisher, KvEventPublishers, MockerConfig, OutputSignal,
};
use dynamo_mocker::engine::create_engine;
use dynamo_mocker::scheduler::SchedulerHandle;
use rand::Rng;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Single-rank example — the scheduler always runs at dp_rank 0.
const DP_RANK: u32 = 0;

/// Fallback when the client does not set `stop_conditions.max_tokens`. The
/// conformance suite exercises this path (single-generate uses `None`).
const DEFAULT_MAX_TOKENS: usize = 16;

/// Upper bound on synthesised top-k alternatives. Caps the per-chunk
/// `top_logprobs` allocation so a client sending `logprobs=u32::MAX`
/// can't drive unbounded memory / CPU here. Matches the OpenAI ceiling.
const MAX_LOGPROBS: u32 = 20;

/// Stamp deterministic synthetic logprobs onto `output` for a single
/// generated token. Top-k alternatives appear when `top_k >= 1`.
fn stamp_synthetic_logprobs(output: &mut LLMEngineOutput, token_id: u32, top_k: u32) {
    let selected_lp = -0.1 * f64::from(token_id % 10);
    output.log_probs = Some(vec![selected_lp]);
    if top_k > 0 {
        let mut entries: Vec<TopLogprob> = Vec::with_capacity(top_k as usize + 1);
        entries.push(TopLogprob {
            rank: 1,
            token_id,
            token: Some(format!("token_id:{token_id}")),
            logprob: selected_lp,
            bytes: None,
        });
        for r in 1..=top_k {
            let alt_id = (token_id + r) % 32000;
            entries.push(TopLogprob {
                rank: r + 1,
                token_id: alt_id,
                token: Some(format!("token_id:{alt_id}")),
                logprob: selected_lp - 0.1 * f64::from(r),
                bytes: None,
            });
        }
        output.top_logprobs = Some(vec![entries]);
    }
}

#[derive(clap::Parser, Debug)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    about = "Dynamo mocker backend — serves the dynamo-mocker scheduler through the backend-common engine connection interface."
)]
struct Args {
    #[command(flatten)]
    common: CommonArgs,

    /// Friendly model name advertised to the frontend.
    #[arg(long, default_value = "mocker-model")]
    model_name: String,

    /// HF repo or local path providing tokenizer + chat template. Leave
    /// empty for name-only registration (no templating).
    #[arg(long, default_value = "")]
    model_path: String,

    /// KV cache block size in tokens. Omit to use the AISimulate backend default.
    #[arg(long)]
    block_size: Option<usize>,

    /// Total KV cache blocks the mocker can allocate.
    #[arg(long, default_value_t = 16384)]
    num_gpu_blocks: usize,

    /// Maximum concurrent sequences the scheduler will admit.
    #[arg(long, default_value_t = 256)]
    max_num_seqs: usize,

    /// Maximum tokens the scheduler will process in a single forward pass.
    #[arg(long, default_value_t = 8192)]
    max_num_batched_tokens: usize,

    /// Wall-clock speedup multiplier relative to the perf model. Higher =
    /// faster simulated forward passes.
    #[arg(long, default_value_t = 1.0)]
    speedup_ratio: f64,

    /// Context length (tokens) advertised to clients. Bump this for
    /// long-context workloads; the effective ceiling is
    /// `num_gpu_blocks * block_size`.
    #[arg(long, default_value_t = 8192)]
    context_length: u32,
}

fn build_engine_args(args: &Args) -> Result<MockerConfig, DynamoError> {
    let mut config = serde_json::json!({
        "dp_size": 1,
        "engine": {
            "backend": EngineType::Vllm,
            "num_gpu_blocks": args.num_gpu_blocks,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "speedup_ratio": args.speedup_ratio,
        },
    });
    if let Some(block_size) = args.block_size {
        config["engine"]["block_size"] = block_size.into();
    }
    MockerConfig::from_value(config).map_err(|e| invalid_argument(format!("mocker args: {e}")))
}

/// Per-request state held by the serving object for as long as the
/// request is in flight. `tx` receives per-forward-pass signals from the
/// shared dispatcher.
struct ActiveEntry {
    tx: mpsc::UnboundedSender<OutputSignal>,
}

/// Removes the request's entry from the active-requests map on any stream
/// exit path — natural completion, cancellation, or an early drop.
struct ActiveRequestGuard {
    uuid: Uuid,
    active: Arc<DashMap<Uuid, ActiveEntry>>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.active.remove(&self.uuid);
    }
}

/// The plugin of the mocker example. Its engine is in this process, so it
/// supports the sidecar host only, and each `connect` starts a scheduler of
/// its own.
pub struct MockerPlugin {
    model_name: String,
    context_length: u32,
    engine_args: MockerConfig,
}

impl MockerPlugin {
    /// Parse the command line into the plugin and the worker settings of
    /// its target.
    pub fn from_args(argv: Option<Vec<String>>) -> Result<(Self, WorkerConfig), DynamoError> {
        let args = match argv {
            Some(a) => <Args as clap::Parser>::try_parse_from(a),
            None => <Args as clap::Parser>::try_parse(),
        }
        .map_err(|e| invalid_argument(e.to_string()))?;

        let engine_args = build_engine_args(&args)?;
        let disaggregation_mode = args.common.disaggregation_mode;
        let (tool_call_parser, reasoning_parser) = if disaggregation_mode.is_prefill() {
            (None, None)
        } else {
            (
                args.common.dyn_tool_call_parser.clone(),
                args.common.dyn_reasoning_parser.clone(),
            )
        };
        let plugin = MockerPlugin {
            model_name: args.model_name.clone(),
            context_length: args.context_length,
            engine_args,
        };
        let structural_tag = args.common.structural_tag(false);
        let config = WorkerConfig {
            model_name: args.model_path,
            served_model_name: Some(args.model_name),
            tool_call_parser,
            reasoning_parser,
            structural_tag,
            ..args.common.worker_config()
        };
        Ok((plugin, config))
    }

    /// Start a scheduler and give the connection that serves it. The role
    /// of the entry is the disaggregation mode of `worker`, so the serving
    /// object and the registration of the host cannot disagree.
    ///
    /// It is not async, so a host cannot drop `connect` between the spawn
    /// of the dispatcher task and the return of the connection that stops
    /// it.
    fn open(&self, worker: WorkerConfig) -> Result<MockerConnection, DynamoError> {
        let cancel = CancellationToken::new();
        let (output_tx, mut output_rx) = mpsc::unbounded_channel::<Vec<OutputSignal>>();
        let scheduler = create_engine(
            self.engine_args.clone(),
            DP_RANK,
            Some(output_tx),
            KvEventPublishers::default(),
            Some(cancel.clone()),
            FpmPublisher::default(),
        )
        .map_err(|error| engine_shutdown(format!("failed to start Mocker scheduler: {error:#}")))?;

        let serving = Arc::new(MockerServing {
            disaggregation_mode: worker.disaggregation_mode,
            request_tx: scheduler.request_sender(),
            active: Arc::new(DashMap::new()),
            stop: cancel.clone(),
        });

        // Fan-out: the scheduler emits one batch per forward pass; each
        // signal carries the per-request uuid so we route it to the
        // matching stream. `biased` ensures shutdown wins over pending
        // batches so we stop forwarding once cancel fires.
        let active = serving.active.clone();
        let dispatcher_cancel = cancel.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = dispatcher_cancel.cancelled() => break,
                    batch = output_rx.recv() => {
                        let Some(batch) = batch else { break };
                        for signal in batch {
                            if let Some(entry) = active.get(&signal.uuid) {
                                let _ = entry.tx.send(signal);
                            }
                        }
                    }
                }
            }
        });

        tracing::info!(
            model = %self.model_name,
            num_gpu_blocks = self.engine_args.num_gpu_blocks,
            block_size = self.engine_args.block_size,
            speedup_ratio = self.engine_args.speedup_ratio,
            "mocker backend started"
        );

        let mut description = Description::new(self.model_name.clone(), worker);
        description.served_model_name = Some(self.model_name.clone());
        description.shapes = Shapes::ONE_IN_MANY_OUT;
        description.tokens = Some(TokenDescription {
            context_length: Some(self.context_length),
            kv_cache_block_size: Some(self.engine_args.block_size as u32),
            total_kv_blocks: Some(self.engine_args.num_gpu_blocks as u64),
            max_num_seqs: (self.engine_args.max_num_seqs != usize::MAX)
                .then_some(self.engine_args.max_num_seqs as u64),
            max_num_batched_tokens: (self.engine_args.max_num_batched_tokens != usize::MAX)
                .then_some(self.engine_args.max_num_batched_tokens as u64),
            max_gpu_lora_count: None,
            data_parallel_size: None,
            data_parallel_start_rank: None,
            enable_eagle: false,
            // Mocker has no real KV transport, so it never advertises a
            // bootstrap address.
            bootstrap_host: None,
            bootstrap_port: None,
        });

        // One Push source for KV events. Its `on_ready` is a no-op — the
        // mocker's scheduler doesn't emit real KV events. Real Rust engines
        // would start a polling thread here that calls `publisher.publish`
        // directly.
        let entry =
            Entry::new(description, EntryServing::Tokens(serving.clone())).with_kv_events(vec![
                KvEventSource::Push {
                    on_ready: Box::new(|_publisher| Ok(())),
                    dp_rank: DP_RANK,
                },
            ]);

        Ok(MockerConnection {
            entries: EntryList::new(vec![entry]),
            serving,
            _scheduler: scheduler,
            released: AtomicBool::new(false),
        })
    }
}

#[async_trait]
impl EnginePlugin for MockerPlugin {
    fn hosts(&self) -> &[HostKind] {
        &[HostKind::Sidecar]
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        Ok(Box::new(self.open(target.worker.clone())?))
    }
}

/// One scheduler and the entry that it serves. The engine is in this
/// process and has no loss to report, so `lost` never resolves.
struct MockerConnection {
    entries: EntryList,
    /// The serving object of the entry. The release fires its `stop`
    /// token, which the scheduler and the dispatcher also have.
    serving: Arc<MockerServing>,
    /// Held for its lifetime side-effect only: the scheduler's internal
    /// `CancelGuard` fires on drop, so keeping the handle alive keeps
    /// the scheduler tasks running for the connection's lifetime.
    _scheduler: Box<dyn SchedulerHandle>,
    released: AtomicBool,
}

impl MockerConnection {
    /// Stop the scheduler and the dispatcher, and end the in-flight
    /// streams. It runs one time: at `close`, or at the drop of a
    /// connection that the host did not close.
    fn release(&self) {
        if self.released.swap(true, Ordering::SeqCst) {
            return;
        }
        // The scheduler and the dispatcher stop, and each open stream
        // selects on this token and ends with a `Cancelled` terminal. The
        // context of a call is the host's: the release does not stop it.
        self.serving.stop.cancel();
        tracing::info!("mocker backend: cleanup invoked");
    }
}

#[async_trait]
impl EngineConnection for MockerConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn close(&self) {
        self.release();
    }
}

impl Drop for MockerConnection {
    fn drop(&mut self) {
        self.release();
    }
}

/// The serving object of the entry: it queues each call on the scheduler
/// of its connection.
struct MockerServing {
    /// Disaggregation role, observed in `call` to switch between the
    /// aggregated path and the simulated prefill / decode handshake.
    disaggregation_mode: DisaggregationMode,
    request_tx: mpsc::UnboundedSender<DirectRequest>,
    active: Arc<DashMap<Uuid, ActiveEntry>>,
    /// Fires at the release of the connection. Each open stream then ends
    /// with a `Cancelled` terminal.
    stop: CancellationToken,
}

#[async_trait]
impl Serving<Tokens> for MockerServing {
    async fn call(
        &self,
        head: TokenHead,
        mut input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        let request = head.join_first(&mut input).await?;

        // The abort of the call only logs. The stream body's `biased`
        // select on `ctx.stopped()` drives the user-visible cancellation
        // — it yields `Cancelled` and the request is removed from
        // `self.active` via the guard's Drop.
        //
        // Scheduler-side: there is no abort API on `SchedulerHandle`, so
        // the mocker scheduler will continue spending simulated compute
        // on this uuid until max_output_tokens.
        let abort_ctx = ctx.inner_arc();
        ctx.on_abort(move || {
            let ctx = abort_ctx.clone();
            async move {
                tracing::debug!(request_id = ctx.id(), "mocker backend: abort requested");
            }
        });

        // Decode workers must receive prefill_result from the prefill peer
        // (the frontend's PrefillRouter forwards it). The mocker doesn't
        // verify the contents — the synthetic handle is opaque — but its
        // presence is the wire-level invariant we want to test.
        if self.disaggregation_mode.is_decode() && request.prefill_result.is_none() {
            return Err(invalid_argument(
                "mocker decode worker received request with no prefill_result; \
                 expected the frontend to forward disaggregated_params from a prefill peer",
            ));
        }

        let uuid = ctx.id().parse().unwrap_or_else(|_| Uuid::new_v4());
        let prompt_len = request.token_ids.len() as u32;
        let requested_max_tokens = request
            .stop_conditions
            .max_tokens
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_MAX_TOKENS);
        let logprobs_top_k = request.output_options.logprobs.map(|k| k.min(MAX_LOGPROBS));
        // Prefill workers only need to populate KV cache for the prompt; cap
        // generation at one token regardless of what the client asked for, so
        // the response carries a single terminal with disaggregated_params.
        let max_output_tokens = if self.disaggregation_mode.is_prefill() {
            1
        } else {
            requested_max_tokens
        };
        let is_prefill = self.disaggregation_mode.is_prefill();

        // max_tokens == 0: nothing to generate, but still need a terminal.
        // Skip the scheduler round-trip entirely — the mocker protocol
        // requires max_output_tokens >= 1. (Prefill always raises the floor
        // to 1, so this branch is unreachable when in prefill mode.)
        if max_output_tokens == 0 {
            return Ok((
                (),
                Box::pin(async_stream::stream! {
                    // Honour cancellation even on this fast path so the
                    // terminal's finish_reason reflects what the client asked for.
                    if ctx.is_stopped() {
                        yield Ok(LLMEngineOutput::cancelled().with_usage(usage(prompt_len, 0)));
                    } else {
                        yield Ok(LLMEngineOutput::length().with_usage(usage(prompt_len, 0)));
                    }
                }),
            ));
        }

        let direct = DirectRequest {
            tokens: request.token_ids.as_ref().clone(),
            max_output_tokens,
            uuid: Some(uuid),
            dp_rank: DP_RANK,
            arrival_timestamp_ms: request.request_timestamp_ms,
            ..Default::default()
        };

        let (tx, mut rx) = mpsc::unbounded_channel::<OutputSignal>();
        self.active.insert(uuid, ActiveEntry { tx });

        // Install the guard before enqueueing so a closed compatibility lane
        // also releases the active entry.
        let guard = ActiveRequestGuard {
            uuid,
            active: self.active.clone(),
        };

        if self.request_tx.send(direct).is_err() {
            return Err(engine_shutdown("scheduler is not accepting requests"));
        }

        let stop = self.stop.clone();
        let stream = async_stream::stream! {
            let _guard = guard;
            let mut generated: u32 = 0;

            loop {
                // `biased` is load-bearing — don't reorder or remove.
                // Two reasons we need it:
                //   1. Prefer cancellation over a pending signal: if
                //      both arms are ready, yield `Cancelled` instead of
                //      one more token.
                //   2. Release ordering: the release of the connection
                //      fires `stop`, which also stops the scheduler. A
                //      stream polled after that can see both `stop` ready
                //      AND a signal or `rx.recv() -> None`; biased picks
                //      `stop`, so we yield `Cancelled` instead of one
                //      more token or the spurious "channel closed before
                //      completion" error.
                tokio::select! {
                    biased;
                    _ = ctx.stopped() => {
                        yield Ok(LLMEngineOutput::cancelled()
                            .with_usage(usage(prompt_len, generated)));
                        break;
                    }
                    _ = stop.cancelled() => {
                        yield Ok(LLMEngineOutput::cancelled()
                            .with_usage(usage(prompt_len, generated)));
                        break;
                    }
                    maybe_signal = rx.recv() => {
                        let Some(signal) = maybe_signal else {
                            yield Ok(LLMEngineOutput::error(
                                "mocker backend: scheduler channel closed before completion".to_string(),
                            ));
                            break;
                        };
                        generated += 1;
                        let token_id = rand::rng().random_range(1000..2000);

                        if signal.completed {
                            // Defensive: the scheduler sets `completed`
                            // exactly when `generated == max_output_tokens`.
                            // If it ever fires early, surface it instead of
                            // silently truncating.
                            if (generated as usize) < max_output_tokens {
                                yield Ok(LLMEngineOutput::error(format!(
                                    "mocker backend: scheduler signalled completion at {generated}/{max_output_tokens} tokens"
                                )));
                                break;
                            }
                            let mut terminal = LLMEngineOutput::length()
                                .with_tokens(vec![token_id])
                                .with_usage(usage(prompt_len, generated));
                            if let Some(k) = logprobs_top_k {
                                stamp_synthetic_logprobs(&mut terminal, token_id, k);
                            }
                            // Prefill workers stamp a synthetic
                            // `disaggregated_params` payload on the terminal
                            // so the frontend's PrefillRouter has something
                            // to forward to the decode peer. The mocker has
                            // no real KV transfer; the handle is opaque and
                            // exists only to exercise the wire format.
                            if is_prefill {
                                terminal.disaggregated_params = Some(Box::new(serde_json::json!({
                                    "mocker_handle": uuid.to_string(),
                                    "completed_tokens": [token_id],
                                })));
                            }
                            yield Ok(terminal);
                            break;
                        }
                        let mut tok = chunk::token(token_id);
                        if let Some(k) = logprobs_top_k {
                            stamp_synthetic_logprobs(&mut tok, token_id, k);
                        }
                        yield Ok(tok);
                    }
                }
            }
        };
        Ok(((), Box::pin(stream)))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use clap::Parser as _;
    use dynamo_backend_common::testing::{
        ConformanceMode, run_plugin_conformance, token_call, tokens_serving,
    };
    use dynamo_backend_common::{
        AsyncEngineContext, BackendError, ErrorType, FinishReason, PreprocessedRequest,
        SamplingOptions, StopConditions,
    };
    use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
    use futures::StreamExt;

    fn test_plugin() -> MockerPlugin {
        let args = Args::try_parse_from(["bin"]).unwrap();
        let engine_args = build_engine_args(&args).unwrap();
        MockerPlugin {
            model_name: args.model_name,
            context_length: args.context_length,
            engine_args,
        }
    }

    /// The target that the binary gives the sidecar runner, with the role `mode`.
    fn target(mode: DisaggregationMode) -> EngineTarget {
        let worker = WorkerConfig {
            disaggregation_mode: mode,
            ..WorkerConfig::default()
        };
        EngineTarget::new(String::new(), HostKind::Sidecar, worker)
    }

    /// Connect as a host does: the connection, and the serving object of its one entry.
    async fn connect(
        mode: DisaggregationMode,
    ) -> (Box<dyn EngineConnection>, Arc<dyn Serving<Tokens>>) {
        let connection = test_plugin()
            .connect(&target(mode))
            .await
            .expect("the mocker engine starts");
        let serving = tokens_serving(&connection.entries().remove(0));
        (connection, serving)
    }

    /// Make one token call as a host does, and give its stream out.
    async fn generate(
        serving: &dyn Serving<Tokens>,
        request: PreprocessedRequest,
        ctx: Arc<dyn AsyncEngineContext>,
    ) -> Result<ReplyStream<LLMEngineOutput>, DynamoError> {
        token_call(serving, request, ctx)
            .await
            .map(|call| call.stream)
    }

    async fn collect_ok(stream: ReplyStream<LLMEngineOutput>) -> Vec<LLMEngineOutput> {
        stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|item| item.expect("engine yielded Err in test"))
            .collect()
    }

    /// [`collect_ok`] under a time limit, for a stream that only the release of its
    /// connection ends: a release that does not end it fails the test.
    async fn collect_in_time(stream: ReplyStream<LLMEngineOutput>) -> Vec<LLMEngineOutput> {
        tokio::time::timeout(Duration::from_secs(5), collect_ok(stream))
            .await
            .expect("the stream must end")
    }

    fn request(max_tokens: Option<u32>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("mocker-model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions {
                max_tokens,
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    /// The tasks that are alive on the runtime of the test, apart from the test itself.
    fn alive_tasks() -> usize {
        tokio::runtime::Handle::current()
            .metrics()
            .num_alive_tasks()
    }

    #[test]
    fn args_parse_with_defaults() {
        let args = Args::try_parse_from(["bin"]).unwrap();
        assert_eq!(args.model_name, "mocker-model");
        assert_eq!(args.max_num_seqs, 256);
        assert_eq!(args.num_gpu_blocks, 16384);
        assert_eq!(args.context_length, 8192);
        assert_eq!(args.common.namespace, "dynamo");
    }

    #[test]
    fn build_engine_args_normalizes_block_size() {
        let args = Args::try_parse_from(["bin"]).unwrap();
        let engine_args = build_engine_args(&args).unwrap();
        // vLLM's default block size after normalization is 64.
        assert_eq!(engine_args.block_size, 64);

        let args = Args::try_parse_from(["bin", "--block-size", "32"]).unwrap();
        assert_eq!(build_engine_args(&args).unwrap().block_size, 32);

        let args = Args::try_parse_from(["bin", "--block-size", "0"]).unwrap();
        assert!(build_engine_args(&args).is_err());
    }

    #[test]
    fn the_plugin_supports_the_sidecar_host_only() {
        assert_eq!(test_plugin().hosts(), [HostKind::Sidecar]);
    }

    #[tokio::test]
    async fn connect_returns_advertised_metadata() {
        for (limit, advertised_limit) in [(256, Some(256)), (usize::MAX, None)] {
            let mut plugin = test_plugin();
            plugin.engine_args.max_num_seqs = limit;
            plugin.engine_args.max_num_batched_tokens = limit;
            let connection = plugin
                .connect(&target(DisaggregationMode::Aggregated))
                .await
                .unwrap();
            let entry = connection.entries().remove(0);
            assert_eq!(entry.description.model, "mocker-model");
            let tokens = entry
                .description
                .tokens
                .as_ref()
                .expect("a tokens entry advertises its token facts");
            assert_eq!(tokens.kv_cache_block_size, Some(64));
            assert_eq!(tokens.total_kv_blocks, Some(16384));
            assert_eq!(tokens.max_num_seqs, advertised_limit);
            assert_eq!(tokens.max_num_batched_tokens, advertised_limit);
            assert_eq!(tokens.context_length, Some(8192));
            connection.close().await;
        }
    }

    #[tokio::test]
    async fn the_entry_has_the_pushed_kv_source_and_no_other_optional_part() {
        let connection = test_plugin()
            .connect(&target(DisaggregationMode::Aggregated))
            .await
            .unwrap();

        let mut entries = connection.entries();
        assert_eq!(entries.len(), 1);
        assert!(
            connection.entries().is_empty(),
            "the entries are given one time"
        );
        let entry = entries.remove(0);
        assert_eq!(entry.description.served_name(), Some("mocker-model"));
        assert_eq!(entry.description.shapes, Shapes::ONE_IN_MANY_OUT);
        assert!(matches!(
            entry.kv_events.as_slice(),
            [KvEventSource::Push { dp_rank: 0, .. }]
        ));
        // The engine reports no load and has no canary: the host counts the calls in flight
        // and sends the canary of the operator, if one is set.
        assert!(entry.load.is_none());
        assert!(entry.canary.is_none());
        assert!(entry.readiness.is_none());
        assert!(entry.loras.is_none());
        assert!(entry.controls.is_none());

        connection.close().await;
    }

    #[test]
    fn from_args_produces_valid_config() {
        let (_plugin, config) = MockerPlugin::from_args(Some(vec![
            "bin".to_string(),
            "--model-name".to_string(),
            "custom-served".to_string(),
            "--model-path".to_string(),
            "org/repo".to_string(),
            "--namespace".to_string(),
            "ns".to_string(),
            "--component".to_string(),
            "comp".to_string(),
        ]))
        .unwrap();
        assert_eq!(config.namespace, "ns");
        assert_eq!(config.component, "comp");
        assert_eq!(config.model_name, "org/repo");
        assert_eq!(config.served_model_name.as_deref(), Some("custom-served"));
    }

    #[tokio::test]
    async fn a_second_connection_does_not_stop_the_first() {
        // Each `connect` starts a scheduler with a cancel token of its own. With one shared
        // token, the release of the second connection would stop the scheduler of the first.
        let (first, first_serving) = connect(DisaggregationMode::Aggregated).await;
        let (second, _second_serving) = connect(DisaggregationMode::Aggregated).await;
        second.close().await;
        drop(second);

        // The first connection must still serve.
        let ctx = Context::new(());
        let stream = generate(&*first_serving, request(Some(2)), ctx.context())
            .await
            .expect("the first connection must still be usable after the second one closed");
        let chunks: Vec<_> = collect_in_time(stream).await;
        let terminal = chunks.last().expect("at least a terminal");
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Length)),
            "stream must still complete normally, got {:?}",
            terminal.finish_reason
        );

        first.close().await;
    }

    #[tokio::test]
    async fn generate_with_zero_max_tokens_emits_empty_length_terminal() {
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let ctx = Context::new(());
        let stream = generate(&*serving, request(Some(0)), ctx.context())
            .await
            .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;

        assert_eq!(chunks.len(), 1, "zero max_tokens should yield one terminal");
        assert!(chunks[0].token_ids.is_empty());
        assert!(matches!(
            chunks[0].finish_reason,
            Some(FinishReason::Length)
        ));
        let u = chunks[0].completion_usage.as_ref().unwrap();
        assert_eq!(u.prompt_tokens, 3);
        assert_eq!(u.completion_tokens, 0);

        connection.close().await;
    }

    #[tokio::test]
    async fn generate_with_zero_max_tokens_honours_cancellation() {
        // The zero-max-tokens fast path checks `ctx.is_stopped()` before
        // choosing its terminal reason. Lock that in so a future refactor
        // can't silently fall back to a Length terminal on cancelled
        // requests.
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let ctx = Context::new(());
        let ctrl = ctx.context();
        ctrl.stop_generating();
        let stream = generate(&*serving, request(Some(0)), ctrl)
            .await
            .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;

        assert_eq!(chunks.len(), 1);
        assert!(matches!(
            chunks[0].finish_reason,
            Some(FinishReason::Cancelled)
        ));

        connection.close().await;
    }

    #[tokio::test]
    async fn generate_runs_to_completion() {
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let ctx = Context::new(());
        let ctrl = ctx.context();
        let stream = generate(&*serving, request(Some(4)), ctrl)
            .await
            .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;

        assert!(!chunks.is_empty(), "expected at least one chunk");
        let terminal = chunks.last().unwrap();
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Length)),
            "expected Length terminal, got {:?}",
            terminal.finish_reason
        );
        let u = terminal.completion_usage.as_ref().unwrap();
        assert_eq!(u.prompt_tokens, 3);
        assert_eq!(u.completion_tokens, 4);

        connection.close().await;
    }

    #[tokio::test]
    async fn generate_cancellation_yields_cancelled_chunk() {
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let ctx = Context::new(());
        let ctrl = ctx.context();
        let stream = generate(&*serving, request(Some(10_000)), ctrl.clone())
            .await
            .expect("stream");
        ctrl.stop_generating();

        let chunks: Vec<_> = collect_ok(stream).await;
        let terminal = chunks.last().expect("at least a terminal");
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Cancelled)),
            "expected Cancelled terminal, got {:?}",
            terminal.finish_reason
        );

        connection.close().await;
    }

    #[tokio::test]
    async fn closed_scheduler_queue_cleans_up_pending_request() {
        let (request_tx, request_rx) = mpsc::unbounded_channel();
        drop(request_rx);
        let serving = MockerServing {
            disaggregation_mode: DisaggregationMode::Aggregated,
            request_tx,
            active: Arc::new(DashMap::new()),
            stop: CancellationToken::new(),
        };

        let result = generate(&serving, request(Some(1)), Context::new(()).context()).await;
        let Err(err) = result else {
            panic!("closed scheduler queue must reject the request");
        };
        assert_eq!(
            err.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert!(
            serving.active.is_empty(),
            "failed enqueue must be removed from active state"
        );
    }

    #[tokio::test]
    async fn mocker_passes_conformance() {
        run_plugin_conformance(
            &test_plugin(),
            &target(DisaggregationMode::Aggregated),
            ConformanceMode::Token,
        )
        .await
        .expect("mocker backend must satisfy conformance");
    }

    #[tokio::test]
    async fn close_ends_an_in_flight_stream_with_a_cancelled_terminal() {
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;
        let mut stream = generate(&*serving, request(Some(10_000)), Context::new(()).context())
            .await
            .expect("stream");
        let first = stream.next().await.expect("a first chunk").unwrap();
        assert!(first.finish_reason.is_none());

        connection.close().await;

        let chunks: Vec<_> = collect_in_time(stream).await;
        let terminal = chunks.last().expect("at least a terminal");
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Cancelled)),
            "expected Cancelled terminal, got {:?}",
            terminal.finish_reason
        );
    }

    /// The context of a call is the host's. The host reads it to tell a client that went
    /// away from a connection that ended, so the release of the connection ends an open call
    /// and does not stop its context.
    #[tokio::test]
    async fn the_release_ends_an_open_call_and_does_not_stop_the_context_of_the_host() {
        for close in [true, false] {
            let (connection, serving) = connect(DisaggregationMode::Aggregated).await;
            let context = Context::new(()).context();
            let mut stream = generate(&*serving, request(Some(10_000)), context.clone())
                .await
                .expect("stream");
            let first = stream.next().await.expect("a first chunk").unwrap();
            assert!(first.finish_reason.is_none());

            if close {
                connection.close().await;
            } else {
                drop(connection);
            }

            let chunks: Vec<_> = collect_in_time(stream).await;
            let terminal = chunks.last().expect("at least a terminal");
            assert!(
                matches!(terminal.finish_reason, Some(FinishReason::Cancelled)),
                "close={close}: expected Cancelled terminal, got {:?}",
                terminal.finish_reason
            );
            assert!(
                !context.is_stopped() && !context.is_killed(),
                "close={close}: the release stopped the context of the host"
            );
        }
    }

    #[tokio::test]
    async fn a_connection_dropped_with_no_close_stops_what_connect_started() {
        assert_eq!(alive_tasks(), 0);
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;
        assert!(
            alive_tasks() >= 2,
            "connect starts the scheduler and the dispatcher"
        );
        let stream = generate(&*serving, request(Some(10_000)), Context::new(()).context())
            .await
            .expect("stream");

        // The host still has the serving object of the entry and an open call.
        drop(connection);

        let chunks: Vec<_> = collect_in_time(stream).await;
        let terminal = chunks.last().expect("at least a terminal");
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Cancelled)),
            "expected Cancelled terminal, got {:?}",
            terminal.finish_reason
        );
        tokio::time::timeout(Duration::from_secs(2), async {
            while alive_tasks() > 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the scheduler and the dispatcher stop when the connection is dropped");

        // The scheduler is gone: the serving object refuses a new call.
        let result = generate(&*serving, request(Some(1)), Context::new(()).context()).await;
        let Err(err) = result else {
            panic!("a call after the release must be refused");
        };
        assert_eq!(
            err.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
    }

    fn request_with_prefill_result(prefill: serde_json::Value) -> PreprocessedRequest {
        use dynamo_backend_common::PrefillResult;
        let mut req = request(Some(8));
        req.prefill_result = Some(PrefillResult {
            disaggregated_params: prefill,
            prompt_tokens_details: None,
        });
        req
    }

    #[tokio::test]
    async fn prefill_mode_emits_one_token_with_disaggregated_params() {
        // Prefill workers must produce exactly one token regardless of the
        // client's max_tokens and stamp the terminal with disaggregated_params
        // so the frontend's PrefillRouter has something to forward to a
        // decode peer. Even if the user asks for 5 tokens, prefill caps to 1.
        let (connection, serving) = connect(DisaggregationMode::Prefill).await;

        let stream = generate(&*serving, request(Some(5)), Context::new(()).context())
            .await
            .expect("stream");
        let chunks = collect_ok(stream).await;

        // Single terminal carrying the disaggregated_params payload.
        assert_eq!(chunks.len(), 1, "prefill must emit exactly one chunk");
        let terminal = &chunks[0];
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Length)),
            "expected Length terminal, got {:?}",
            terminal.finish_reason
        );
        let params = terminal
            .disaggregated_params
            .as_ref()
            .expect("prefill terminal must carry disaggregated_params");
        assert!(params.get("mocker_handle").is_some());
        let usage = terminal.completion_usage.as_ref().unwrap();
        assert_eq!(usage.completion_tokens, 1);

        connection.close().await;
    }

    #[tokio::test]
    async fn decode_mode_rejects_request_without_prefill_result() {
        // The frontend's PrefillRouter is responsible for forwarding the
        // prefill peer's disaggregated_params on the decode request. If it
        // doesn't, the call must fail loudly with InvalidArgument so the
        // misconfiguration surfaces immediately instead of producing
        // silently-incorrect tokens.
        let (connection, serving) = connect(DisaggregationMode::Decode).await;

        let result = generate(&*serving, request(Some(2)), Context::new(()).context()).await;
        let Err(err) = result else {
            panic!("decode without prefill_result must error");
        };
        assert_eq!(
            err.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );

        connection.close().await;
    }

    #[tokio::test]
    async fn decode_mode_runs_to_completion_when_prefill_result_provided() {
        let (connection, serving) = connect(DisaggregationMode::Decode).await;

        let req = request_with_prefill_result(serde_json::json!({
            "mocker_handle": "synthetic-from-test",
        }));
        let stream = generate(&*serving, req, Context::new(()).context())
            .await
            .expect("stream");
        let chunks = collect_ok(stream).await;

        // Decode workers run normally — only the prefill_result presence
        // check is gated; max_tokens is honoured as written.
        let terminal = chunks.last().expect("at least a terminal");
        assert!(
            matches!(terminal.finish_reason, Some(FinishReason::Length)),
            "expected Length terminal, got {:?}",
            terminal.finish_reason
        );
        // Decode must NOT stamp a new disaggregated_params on its response —
        // that's the prefill role.
        assert!(terminal.disaggregated_params.is_none());

        connection.close().await;
    }

    #[tokio::test]
    async fn from_args_propagates_disaggregation_mode_to_worker_config_and_engine() {
        // The mode flows two places: onto WorkerConfig (consumed by the
        // Rust Worker for registration) and onto the serving object of the
        // connection (consumed in call() for per-mode dispatch). Both must
        // agree — a mismatch would mean the engine ran prefill logic
        // while the runtime registered as decode (or vice versa).
        let (plugin, config) = MockerPlugin::from_args(Some(vec![
            "bin".to_string(),
            "--disaggregation-mode".to_string(),
            "prefill".to_string(),
        ]))
        .unwrap();
        assert_eq!(config.disaggregation_mode, DisaggregationMode::Prefill);
        let connection = plugin.open(config).unwrap();
        assert_eq!(
            connection.serving.disaggregation_mode,
            DisaggregationMode::Prefill
        );
        let entry = connection.entries().remove(0);
        assert_eq!(entry.description.role(), DisaggregationMode::Prefill);
    }

    fn request_with_logprobs(max_tokens: u32, logprobs: Option<u32>) -> PreprocessedRequest {
        use dynamo_backend_common::OutputOptions;
        let mut req = request(Some(max_tokens));
        req.output_options = OutputOptions {
            logprobs,
            ..Default::default()
        };
        req
    }

    #[tokio::test]
    async fn logprobs_absent_when_not_requested() {
        // Default request has output_options.logprobs = None — confirm no
        // log_probs / top_logprobs leak onto chunks.
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let stream = generate(&*serving, request(Some(3)), Context::new(()).context())
            .await
            .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;
        for c in &chunks {
            assert!(c.log_probs.is_none());
            assert!(c.top_logprobs.is_none());
        }

        connection.close().await;
    }

    #[tokio::test]
    async fn logprobs_zero_emits_selected_only() {
        // logprobs=Some(0) means "selected token logprob only" — no top-k.
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let stream = generate(
            &*serving,
            request_with_logprobs(2, Some(0)),
            Context::new(()).context(),
        )
        .await
        .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;
        for c in &chunks {
            assert_eq!(c.log_probs.as_ref().map(|v| v.len()), Some(1));
            assert!(c.top_logprobs.is_none());
        }

        connection.close().await;
    }

    #[tokio::test]
    async fn logprobs_with_top_k_emits_alternatives() {
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let stream = generate(
            &*serving,
            request_with_logprobs(2, Some(3)),
            Context::new(()).context(),
        )
        .await
        .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;
        for c in &chunks {
            let top = c.top_logprobs.as_ref().expect("top_logprobs populated");
            assert_eq!(top.len(), 1, "one position per emitted token");
            // k=3 -> selected + 3 alternatives = 4 entries.
            assert_eq!(top[0].len(), 4);
            let ranks: Vec<u32> = top[0].iter().map(|e| e.rank).collect();
            assert_eq!(ranks, vec![1, 2, 3, 4]);
        }

        connection.close().await;
    }

    #[tokio::test]
    async fn logprobs_top_k_is_clamped_to_max() {
        // A client request asking for an unbounded number of top
        // logprobs must get capped at MAX_LOGPROBS so the per-chunk
        // top-k allocation stays bounded.
        let (connection, serving) = connect(DisaggregationMode::Aggregated).await;

        let stream = generate(
            &*serving,
            request_with_logprobs(1, Some(u32::MAX)),
            Context::new(()).context(),
        )
        .await
        .expect("stream");
        let chunks: Vec<_> = collect_ok(stream).await;
        for c in &chunks {
            let top = c.top_logprobs.as_ref().expect("top_logprobs populated");
            assert_eq!(top[0].len() as u32, MAX_LOGPROBS + 1);
        }

        connection.close().await;
    }
}
