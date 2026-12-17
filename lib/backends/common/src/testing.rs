// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conformance test kit for [`LLMEngine`] and [`RawEngine`] implementations.
//!
//! Engines wire themselves into the test suite with one call —
//! [`run_conformance`] for token engines, [`run_encode_conformance`] for
//! Encode-role engines, and [`run_raw_conformance`] for raw media engines:
//!
//! ```ignore
//! #[tokio::test]
//! async fn my_engine_satisfies_contract() {
//!     dynamo_backend_common::testing::run_conformance(MyEngine::new_for_test)
//!         .await
//!         .expect("conformance");
//! }
//! ```
//!
//! The kit takes a factory rather than a pre-built engine so it can
//! construct one engine for the main lifecycle test and a second,
//! pristine engine for the "cleanup before start" check — the latter
//! mirrors `Worker`'s post-start-failure cleanup path and would not
//! work on an already-started engine.
//!
//! # The connection interface
//!
//! The kit of a plugin of the connection interface ([`crate::connection`]):
//!
//! - [`run_plugin_conformance`] checks an [`EnginePlugin`] through `connect`, `entries`, `call`,
//!   `lost` and `close`.
//! - [`token_call`] makes one token call on a serving object with no host, and
//!   [`TokenCall::abort`] runs the abort that the plugin gave for it.
//! - [`FakePlugin`] is a plugin whose engine is a script. The tests of the hosts use it.
//!
//! Gated behind the `testing` cargo feature; intended for `[dev-dependencies]`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_frontend_protocols::worker::preprocessor::{MultimodalData, PreprocessedRequest};
use dynamo_frontend_protocols::worker::{
    FinishReason, OutputOptions, SamplingOptions, StopConditions,
};
use dynamo_runtime::engine::AsyncEngineContext;
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
use futures::{FutureExt, StreamExt};
use tokio::sync::watch;
use tokio::time::Instant;

use crate::connection::{
    AbortSlot, CallContext, Description, EngineConnection, EnginePlugin, EngineTarget, Entry,
    EntryList, EntryServing, HostKind, ItemStream, KvEventSource, Payload, PayloadKind,
    ReplyStream, Serving, Shapes, TokenDescription, TokenHead, TokenInput, Tokens,
};
use crate::engine::{GenerateContext, LLMEngine, LLMEngineOutput, RawEngine, chunk};
use crate::error::{DynamoError, cannot_connect, invalid_argument};
use crate::host::accept::{accept, accept_plugin};
use crate::host::hosted::connect_with_limit;
use crate::host::limits::CLOSE_LIMIT;
use crate::metrics::{EngineMetrics, TestHierarchy};
use ConformanceFailure::*;

const DEFAULT_CANCEL_DEADLINE: Duration = Duration::from_secs(2);

/// Fresh, non-cancelled context suitable for a single `generate` call.
pub fn mock_context() -> Arc<dyn AsyncEngineContext> {
    Context::<()>::new(()).context()
}

/// Context that auto-triggers `stop_generating()` after `after` has elapsed.
///
/// Must be called from within a running tokio runtime (uses `tokio::spawn`).
pub fn cancelling_context(after: Duration) -> Arc<dyn AsyncEngineContext> {
    let ctx = Context::<()>::new(()).context();
    let ctx2 = ctx.clone();
    tokio::spawn(async move {
        tokio::time::sleep(after).await;
        ctx2.stop_generating();
    });
    ctx
}

/// Which conformance check failed, and why.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConformanceFailure {
    StartFailed(String),
    EmptyModelInConfig,
    /// A `RawEngine` populated `EngineConfig.llm` — raw media engines have no
    /// token pipeline, so they must leave the registration sub-record `None`.
    RawEngineAdvertisedLlmRegistration,
    GenerateFailed(String),
    NoChunksYielded,
    ChunkAfterTerminal,
    NoTerminalChunk,
    StreamYieldedError(String),
    ConcurrentGenerateFailed(String),
    CancellationNotObserved {
        after: Duration,
    },
    CancellationIgnored,
    CleanupFailed(String),
    SecondCleanupFailed(String),
    CleanupWithoutStartFailed(String),
    KvEventSourcesFailed(String),
    KvEventSourcesNotIdempotent,
    SetupMetricsFailed(String),
    ComponentMetricsNotIdempotent,
    /// The engine's terminal `completion_usage.completion_tokens` doesn't
    /// match the sum of `chunk.token_ids.len()` it emitted across the
    /// stream. The framework records `output_tokens` from the chunk-token
    /// sum; a divergence means the engine's internal bookkeeping disagrees
    /// with what it actually streamed.
    CompletionTokensMismatch {
        chunked: usize,
        reported: u32,
    },
    /// Encode conformance requires exactly one terminal handoff chunk.
    EncodeChunkCount {
        count: usize,
    },
    /// Encode terminals use the standard `Stop` finish reason.
    EncodeTerminalExpected,
    /// Encode workers produce a handoff payload, not generated tokens.
    EncodeTokensNotEmpty {
        count: usize,
    },
    /// Encode terminal usage must describe a zero-token handoff response.
    EncodeUsageMismatch {
        expected_prompt: u32,
        prompt: u32,
        completion: u32,
        total: u32,
    },
    /// The encoder handoff contract is object-shaped at every boundary.
    EncoderResultExpectedObject,
    /// `connect` of the plugin gave an error.
    ConnectFailed(String),
    /// A host does not serve the plugin or its connection. The text is the reason.
    ConnectionRejected(String),
    /// The description of the tokens entry has an empty model id.
    EmptyModel,
    /// `call` of the serving object gave an error.
    CallFailed(String),
    /// One of the calls that ran at the same time gave an error or an empty stream.
    ConcurrentCallFailed(String),
    /// Two KV event sources of the entry have the same data-parallel rank.
    KvEventRanksNotUnique,
    /// A second connection to the same engine gave different data-parallel ranks.
    KvEventRanksChanged,
    /// `lost` resolved while the suite used the connection.
    LostWhileServing(String),
    /// `close` did not end in its time limit. `call` says which `close` of the suite it was.
    CloseNotEnded {
        call: &'static str,
        after: Duration,
    },
}

impl std::fmt::Display for ConformanceFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartFailed(m) => write!(f, "start() failed: {m}"),
            EmptyModelInConfig => write!(f, "EngineConfig.model is empty"),
            RawEngineAdvertisedLlmRegistration => write!(
                f,
                "RawEngine populated EngineConfig.llm; raw media engines have no \
                 token pipeline and must leave it None"
            ),
            GenerateFailed(m) => write!(f, "generate() failed: {m}"),
            NoChunksYielded => write!(f, "generate() stream yielded no chunks"),
            ChunkAfterTerminal => write!(f, "chunk yielded after terminal chunk"),
            NoTerminalChunk => write!(f, "stream ended without a terminal chunk"),
            StreamYieldedError(m) => write!(f, "engine stream yielded Err: {m}"),
            ConcurrentGenerateFailed(m) => {
                write!(f, "concurrent generate() calls failed: {m}")
            }
            CancellationNotObserved { after } => write!(
                f,
                "stream did not terminate within {after:?} after cancellation"
            ),
            CancellationIgnored => write!(
                f,
                "stream terminated but terminal chunk's finish_reason was not Cancelled \
                 (engine must emit FinishReason::Cancelled when it observes cancellation)"
            ),
            CleanupFailed(m) => write!(f, "cleanup() failed: {m}"),
            SecondCleanupFailed(m) => {
                write!(f, "second cleanup() call failed (must be idempotent): {m}")
            }
            CleanupWithoutStartFailed(m) => write!(
                f,
                "cleanup() failed on a never-started engine: {m} \
                 (Worker calls cleanup() after start() raises, so engines must \
                 be null-safe against partial / no allocation)"
            ),
            KvEventSourcesFailed(m) => write!(f, "kv_event_sources() failed: {m}"),
            KvEventSourcesNotIdempotent => write!(
                f,
                "kv_event_sources() returned different dp_rank set on a second call \
                 (the descriptor list must be stable for the engine's lifetime)"
            ),
            SetupMetricsFailed(m) => write!(f, "setup_metrics() failed: {m}"),
            ComponentMetricsNotIdempotent => write!(
                f,
                "setup_metrics().dp_ranks returned different ranks across calls \
                 (the rank set must be stable for the engine's lifetime)"
            ),
            CompletionTokensMismatch { chunked, reported } => write!(
                f,
                "engine emitted {chunked} tokens across the stream but reported \
                 completion_usage.completion_tokens = {reported} on the terminal \
                 (engine bookkeeping diverges from streamed output)"
            ),
            EncodeChunkCount { count } => write!(
                f,
                "encode generate() must yield exactly one terminal chunk; got {count}"
            ),
            EncodeTerminalExpected => write!(
                f,
                "encode generate() must yield a terminal chunk with \
                 finish_reason = FinishReason::Stop"
            ),
            EncodeTokensNotEmpty { count } => write!(
                f,
                "encode terminal chunk must have empty token_ids; got {count} tokens"
            ),
            EncodeUsageMismatch {
                expected_prompt,
                prompt,
                completion,
                total,
            } => write!(
                f,
                "encode terminal usage must report prompt={expected_prompt}, completion=0, \
                 total={expected_prompt}; got prompt={prompt}, completion={completion}, \
                 total={total}"
            ),
            EncoderResultExpectedObject => write!(
                f,
                "encode terminal chunk must carry an object-shaped encoder_result"
            ),
            ConnectFailed(m) => write!(f, "connect() failed: {m}"),
            ConnectionRejected(reason) => write!(f, "a host rejects the connection: {reason}"),
            EmptyModel => write!(f, "Description.model of the tokens entry is empty"),
            CallFailed(m) => write!(f, "call() failed: {m}"),
            ConcurrentCallFailed(m) => write!(f, "concurrent call()s failed: {m}"),
            KvEventRanksNotUnique => write!(
                f,
                "two KV event sources of the entry have the same dp_rank \
                 (an entry has one source for each data-parallel rank)"
            ),
            KvEventRanksChanged => write!(
                f,
                "a second connection gave KV event sources with different dp_ranks \
                 (each connect reads the same engine)"
            ),
            LostWhileServing(m) => write!(f, "lost() resolved while the connection served: {m}"),
            CloseNotEnded { call, after } => {
                write!(f, "{call} did not end within {after:?}")
            }
        }
    }
}

impl std::error::Error for ConformanceFailure {}

/// Run the full conformance suite against an engine.
///
/// Takes a factory rather than a built engine so the kit can construct
/// a second, pristine engine for the "cleanup before start" check.
pub async fn run_conformance<E, F>(mut factory: F) -> Result<(), ConformanceFailure>
where
    E: LLMEngine,
    F: FnMut() -> E,
{
    let engine = factory();

    // 1. start() returns non-empty model.
    let config = engine
        .start(0)
        .await
        .map_err(|e| StartFailed(e.to_string()))?;
    if config.model.is_empty() {
        return Err(EmptyModelInConfig);
    }

    // 2. KV-aware-routing source descriptors satisfy their contracts:
    //    - kv_event_sources doesn't error; rank set is stable across calls
    //    - setup_metrics doesn't error against a synthetic EngineMetrics
    //    - returned MetricsBindings.dp_ranks are stable across calls
    //
    //    Run before generate() to match Worker's actual call order
    //    (publishers wire up between start() and serve).
    check_kv_event_sources(&engine).await?;
    check_setup_metrics(&engine).await?;

    // 4. A plain generate() yields a well-formed stream ending in a terminal chunk.
    check_single_generate(&engine, &config.model).await?;

    // 5. Interleaved generate() calls both complete — catches shared-state bugs.
    //    Uses tokio::join! under the test runtime (single-threaded by default),
    //    so this is interleaving rather than true parallelism.
    check_concurrent_generates(&engine, &config.model, LlmConformanceMode::Token).await?;

    // 6. Cancellation is observed within a bounded deadline.
    check_cancellation(
        &engine,
        &config.model,
        LlmConformanceMode::Token,
        DEFAULT_CANCEL_DEADLINE,
    )
    .await?;

    // 7. cleanup() succeeds and is idempotent.
    engine
        .cleanup()
        .await
        .map_err(|e| CleanupFailed(e.to_string()))?;
    engine
        .cleanup()
        .await
        .map_err(|e| SecondCleanupFailed(e.to_string()))?;

    // 8. cleanup() is safe on a never-started engine — mirrors the path
    //    `Worker` takes after `start()` raises. Engines must guard each
    //    allocated resource with a null-check.
    let fresh = factory();
    fresh
        .cleanup()
        .await
        .map_err(|e| CleanupWithoutStartFailed(e.to_string()))?;

    Ok(())
}

/// Run the Encode-role conformance suite against an [`LLMEngine`].
///
/// Encode engines have a narrower response shape than token generators, but
/// share the same routing, metrics, concurrency, cancellation, and cleanup
/// lifecycle contracts.
pub async fn run_encode_conformance<E, F>(mut factory: F) -> Result<(), ConformanceFailure>
where
    E: LLMEngine,
    F: FnMut() -> E,
{
    let engine = factory();
    let config = engine
        .start(0)
        .await
        .map_err(|e| StartFailed(e.to_string()))?;
    if config.model.is_empty() {
        return Err(EmptyModelInConfig);
    }

    check_kv_event_sources(&engine).await?;
    check_setup_metrics(&engine).await?;
    check_encode_generate(&engine, &config.model).await?;
    check_concurrent_generates(&engine, &config.model, LlmConformanceMode::Encode).await?;
    check_cancellation(
        &engine,
        &config.model,
        LlmConformanceMode::Encode,
        DEFAULT_CANCEL_DEADLINE,
    )
    .await?;

    engine
        .cleanup()
        .await
        .map_err(|e| CleanupFailed(e.to_string()))?;
    engine
        .cleanup()
        .await
        .map_err(|e| SecondCleanupFailed(e.to_string()))?;

    let fresh = factory();
    fresh
        .cleanup()
        .await
        .map_err(|e| CleanupWithoutStartFailed(e.to_string()))?;

    Ok(())
}

async fn check_encode_generate<E: LLMEngine>(
    engine: &E,
    model: &str,
) -> Result<(), ConformanceFailure> {
    let request = encode_request(model);
    let expected_prompt = request.token_ids.len() as u32;
    let stream = engine
        .generate(request, GenerateContext::new(mock_context(), None))
        .await
        .map_err(|e| GenerateFailed(e.to_string()))?;
    let items: Vec<_> = stream.collect().await;
    validate_encode_items(items, expected_prompt)
}

fn validate_encode_items(
    items: Vec<Result<crate::engine::LLMEngineOutput, crate::error::DynamoError>>,
    expected_prompt: u32,
) -> Result<(), ConformanceFailure> {
    if items.len() != 1 {
        return Err(EncodeChunkCount { count: items.len() });
    }
    let chunk = items
        .into_iter()
        .next()
        .expect("length checked")
        .map_err(|e| StreamYieldedError(e.to_string()))?;

    if !matches!(chunk.finish_reason, Some(FinishReason::Stop)) {
        return Err(EncodeTerminalExpected);
    }
    if !chunk.token_ids.is_empty() {
        return Err(EncodeTokensNotEmpty {
            count: chunk.token_ids.len(),
        });
    }
    if !chunk.encoder_result.as_ref().is_some_and(|v| v.is_object()) {
        return Err(EncoderResultExpectedObject);
    }
    if let Some(usage) = chunk.completion_usage.as_ref()
        && (usage.prompt_tokens != expected_prompt
            || usage.completion_tokens != 0
            || usage.total_tokens != expected_prompt)
    {
        return Err(EncodeUsageMismatch {
            expected_prompt,
            prompt: usage.prompt_tokens,
            completion: usage.completion_tokens,
            total: usage.total_tokens,
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum LlmConformanceMode {
    Token,
    Encode,
}

fn request(model: &str) -> PreprocessedRequest {
    // Keep conformance smokes bounded for real LLM engines. The separate
    // cancellation check still requests enough tokens to catch ignored cancels.
    request_with_max_tokens(model, Some(8))
}

pub(crate) fn request_with_max_tokens(model: &str, max_tokens: Option<u32>) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model(model.to_string())
        .token_ids(vec![1, 2, 3])
        .stop_conditions(StopConditions {
            max_tokens,
            ..Default::default()
        })
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .expect("build request")
}

fn encode_request(model: &str) -> PreprocessedRequest {
    let multi_modal_data = std::collections::HashMap::from([(
        "image".to_string(),
        vec![MultimodalData::RawUrl(
            "data:image/png;base64,AA==".to_string(),
        )],
    )]);
    PreprocessedRequest::builder()
        .model(model.to_string())
        .token_ids(vec![1, 2, 3])
        .multi_modal_data(Some(multi_modal_data))
        .mm_processor_kwargs(Some(serde_json::json!({ "min_pixels": 64 })))
        .stop_conditions(StopConditions {
            max_tokens: Some(8),
            ..Default::default()
        })
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .expect("build encode request")
}

async fn check_single_generate<E: LLMEngine>(
    engine: &E,
    model: &str,
) -> Result<(), ConformanceFailure> {
    let ctx = mock_context();
    let stream = engine
        .generate(request(model), GenerateContext::new(ctx, None))
        .await
        .map_err(|e| GenerateFailed(e.to_string()))?;
    validate_token_items(stream.collect().await)
}

/// The checks of the stream out of one token call: it is not empty, it has no error, exactly
/// one terminal chunk is its last item, and the usage of the terminal chunk, if it has one,
/// counts the tokens of the stream.
fn validate_token_items(
    items: Vec<Result<LLMEngineOutput, DynamoError>>,
) -> Result<(), ConformanceFailure> {
    if items.is_empty() {
        return Err(NoChunksYielded);
    }
    let mut chunks = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Ok(c) => chunks.push(c),
            Err(e) => return Err(StreamYieldedError(e.to_string())),
        }
    }
    let mut terminal_idx = None;
    for (i, c) in chunks.iter().enumerate() {
        if c.finish_reason.is_some() {
            if terminal_idx.is_some() {
                return Err(ChunkAfterTerminal);
            }
            terminal_idx = Some(i);
        }
    }
    let terminal_idx = match terminal_idx {
        Some(i) if i == chunks.len() - 1 => i,
        Some(_) => return Err(ChunkAfterTerminal),
        None => return Err(NoTerminalChunk),
    };

    // Engine bookkeeping self-consistency: if the engine reports its own
    // completion_tokens count on the terminal chunk, it must agree with the
    // tokens it actually emitted. Skip when the engine doesn't report.
    if let Some(usage) = chunks[terminal_idx].completion_usage.as_ref() {
        let chunked: usize = chunks.iter().map(|c| c.token_ids.len()).sum();
        if chunked != usage.completion_tokens as usize {
            return Err(CompletionTokensMismatch {
                chunked,
                reported: usage.completion_tokens,
            });
        }
    }
    Ok(())
}

async fn check_concurrent_generates<E: LLMEngine>(
    engine: &E,
    model: &str,
    mode: LlmConformanceMode,
) -> Result<(), ConformanceFailure> {
    // 8 in-flight streams — enough to catch state-tramping under interleaved
    // polls. Under a single-threaded test runtime this is interleaving rather
    // than true parallelism, but it still exercises shared-state correctness.
    const CONCURRENT: usize = 8;
    let futs = (0..CONCURRENT).map(|_| async {
        let ctx = mock_context();
        let request = match mode {
            LlmConformanceMode::Token => request(model),
            LlmConformanceMode::Encode => encode_request(model),
        };
        let expected_prompt = request.token_ids.len() as u32;
        let stream = engine
            .generate(request, GenerateContext::new(ctx, None))
            .await
            .map_err(|e| ConcurrentGenerateFailed(e.to_string()))?;
        match mode {
            LlmConformanceMode::Token => {
                let n = stream.count().await;
                if n == 0 {
                    Err(ConcurrentGenerateFailed("stream was empty".to_string()))
                } else {
                    Ok(())
                }
            }
            LlmConformanceMode::Encode => {
                validate_encode_items(stream.collect().await, expected_prompt)
            }
        }
    });
    for result in futures::future::join_all(futs).await {
        result?;
    }
    Ok(())
}

async fn check_kv_event_sources<E: LLMEngine>(engine: &E) -> Result<(), ConformanceFailure> {
    let first = engine
        .kv_event_sources()
        .await
        .map_err(|e| KvEventSourcesFailed(e.to_string()))?;
    let second = engine
        .kv_event_sources()
        .await
        .map_err(|e| KvEventSourcesFailed(e.to_string()))?;
    let ranks_a: Vec<u32> = first.iter().map(|s| s.dp_rank()).collect();
    let ranks_b: Vec<u32> = second.iter().map(|s| s.dp_rank()).collect();
    if ranks_a != ranks_b {
        return Err(KvEventSourcesNotIdempotent);
    }
    Ok(())
}

async fn check_setup_metrics<E: LLMEngine>(engine: &E) -> Result<(), ConformanceFailure> {
    let make_ctx = |metrics: &'static EngineMetrics| crate::engine::MetricsCtx {
        model: "test-model",
        component: "test",
        model_load_time_seconds: 0.0,
        metrics,
    };
    // Leaking is fine in a test — the EngineMetrics handle is short-lived
    // and we need a 'static borrow for both calls. Alternative would be
    // separate `EngineMetrics` per call with a thread_local; cleaner to leak.
    let metrics: &'static EngineMetrics = Box::leak(Box::new(EngineMetrics::from_hierarchy(
        TestHierarchy::new(),
    )));

    let bindings_a = engine
        .setup_metrics(make_ctx(metrics))
        .await
        .map_err(|e| SetupMetricsFailed(e.to_string()))?;
    let bindings_b = engine
        .setup_metrics(make_ctx(metrics))
        .await
        .map_err(|e| SetupMetricsFailed(e.to_string()))?;

    if bindings_a.dp_ranks != bindings_b.dp_ranks {
        return Err(ComponentMetricsNotIdempotent);
    }
    // `on_publisher_ready` callbacks from both bindings are dropped without
    // invocation — they're FnOnce, so this just confirms engines aren't
    // capturing side-effects we'd inadvertently fire twice.
    Ok(())
}

async fn check_cancellation<E: LLMEngine>(
    engine: &E,
    model: &str,
    mode: LlmConformanceMode,
    deadline: Duration,
) -> Result<(), ConformanceFailure> {
    // Request enough tokens that an engine which ignores cancellation
    // can't finish naturally before the deadline fires.
    const LONG_MAX_TOKENS: u32 = 10_000;

    let ctx = mock_context();
    let request = match mode {
        LlmConformanceMode::Token => request_with_max_tokens(model, Some(LONG_MAX_TOKENS)),
        LlmConformanceMode::Encode => encode_request(model),
    };
    let stream = engine
        .generate(request, GenerateContext::new(ctx.clone(), None))
        .await
        .map_err(|e| GenerateFailed(e.to_string()))?;

    // Cancel as soon as the stream is live. The engine's body hasn't been
    // polled yet, so its first `is_stopped()` check will observe the flag
    // regardless of engine speed — no timer race.
    ctx.stop_generating();

    let items = tokio::time::timeout(deadline, async {
        let mut s = stream;
        let mut out = Vec::new();
        while let Some(c) = s.next().await {
            out.push(c);
        }
        out
    })
    .await
    .map_err(|_| CancellationNotObserved { after: deadline })?;

    validate_cancelled_items(&items)
}

/// The check of a stream whose call was cancelled: its last item is a `Cancelled` terminal.
fn validate_cancelled_items(
    items: &[Result<LLMEngineOutput, DynamoError>],
) -> Result<(), ConformanceFailure> {
    match items.last() {
        Some(Ok(c)) if matches!(c.finish_reason, Some(FinishReason::Cancelled)) => Ok(()),
        Some(Ok(_)) => Err(CancellationIgnored),
        Some(Err(e)) => Err(StreamYieldedError(e.to_string())),
        None => Err(NoChunksYielded),
    }
}

// ---------------------------------------------------------------------------
// RawEngine conformance — the raw-media analog of the suite above.
//
// Raw responses are opaque JSON objects: no `finish_reason`, no token
// bookkeeping, and no `kv_event_sources`. So the raw checks pin only the
// modality-neutral contract — a well-formed stream, concurrency safety, and
// prompt cancellation (measured purely as "the stream terminates", since
// there's no Cancelled marker to assert).
// ---------------------------------------------------------------------------

/// Run the raw-media conformance suite against a [`RawEngine`] implementation.
///
/// Like [`run_conformance`], takes a factory so the kit can build a second,
/// pristine engine for the "cleanup before start" check.
pub async fn run_raw_conformance<E, F>(mut factory: F) -> Result<(), ConformanceFailure>
where
    E: RawEngine,
    F: FnMut() -> E,
{
    let engine = factory();

    // 1. start() returns a non-empty model and — for a raw engine — leaves
    //    the token-pipeline `llm` registration sub-record unset.
    let config = engine
        .start(0)
        .await
        .map_err(|e| StartFailed(e.to_string()))?;
    if config.model.is_empty() {
        return Err(EmptyModelInConfig);
    }
    if config.llm.is_some() {
        return Err(RawEngineAdvertisedLlmRegistration);
    }

    // 2. A plain generate() yields a well-formed (non-empty, all-Ok) stream.
    check_single_generate_raw(&engine).await?;

    // 3. Interleaved generate() calls all complete — catches shared-state bugs.
    check_concurrent_generates_raw(&engine).await?;

    // 4. Cancellation is observed within a bounded deadline.
    check_cancellation_raw(&engine, DEFAULT_CANCEL_DEADLINE).await?;

    // 5. cleanup() succeeds and is idempotent.
    engine
        .cleanup()
        .await
        .map_err(|e| CleanupFailed(e.to_string()))?;
    engine
        .cleanup()
        .await
        .map_err(|e| SecondCleanupFailed(e.to_string()))?;

    // 6. cleanup() is safe on a never-started engine — mirrors Worker's
    //    post-start-failure path.
    let fresh = factory();
    fresh
        .cleanup()
        .await
        .map_err(|e| CleanupWithoutStartFailed(e.to_string()))?;

    Ok(())
}

/// A raw request body. `steps` lets the cancellation check ask for a long
/// stream that only ends early if the engine observes cancellation; engines
/// that don't read it just serve their normal (short) response.
fn raw_request(steps: Option<u64>) -> serde_json::Value {
    match steps {
        Some(n) => serde_json::json!({ "prompt": "ping", "steps": n }),
        None => serde_json::json!({ "prompt": "ping" }),
    }
}

async fn check_single_generate_raw<E: RawEngine>(engine: &E) -> Result<(), ConformanceFailure> {
    let ctx = mock_context();
    let stream = engine
        .generate(raw_request(None), GenerateContext::new(ctx, None))
        .await
        .map_err(|e| GenerateFailed(e.to_string()))?;
    let items: Vec<_> = stream.collect().await;
    if items.is_empty() {
        return Err(NoChunksYielded);
    }
    for item in items {
        if let Err(e) = item {
            return Err(StreamYieldedError(e.to_string()));
        }
    }
    Ok(())
}

async fn check_concurrent_generates_raw<E: RawEngine>(
    engine: &E,
) -> Result<(), ConformanceFailure> {
    const CONCURRENT: usize = 8;
    let futs = (0..CONCURRENT).map(|_| async {
        let ctx = mock_context();
        let stream = engine
            .generate(raw_request(None), GenerateContext::new(ctx, None))
            .await
            .map_err(|e| ConcurrentGenerateFailed(e.to_string()))?;
        let n = stream.count().await;
        if n == 0 {
            Err(ConcurrentGenerateFailed("stream was empty".to_string()))
        } else {
            Ok(())
        }
    });
    for result in futures::future::join_all(futs).await {
        result?;
    }
    Ok(())
}

async fn check_cancellation_raw<E: RawEngine>(
    engine: &E,
    deadline: Duration,
) -> Result<(), ConformanceFailure> {
    // Ask for a long stream so an engine that ignores cancellation can't
    // drain it within the deadline.
    const LONG_STEPS: u64 = 100_000;

    let ctx = mock_context();
    let stream = engine
        .generate(
            raw_request(Some(LONG_STEPS)),
            GenerateContext::new(ctx.clone(), None),
        )
        .await
        .map_err(|e| GenerateFailed(e.to_string()))?;

    // Cancel before the first poll, mirroring check_cancellation.
    ctx.stop_generating();

    // Raw responses carry no finish_reason, so conformance is purely "the
    // stream terminates promptly". Draining to completion within the deadline
    // is the success condition.
    tokio::time::timeout(deadline, async {
        let mut s = stream;
        while s.next().await.is_some() {}
    })
    .await
    .map_err(|_| CancellationNotObserved { after: deadline })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The connection interface: one token call with no host.
// ---------------------------------------------------------------------------

/// One token call that a test makes on a serving object, with no host.
pub struct TokenCall {
    /// The stream out of the call.
    pub stream: ReplyStream<LLMEngineOutput>,
    abort: AbortSlot,
}

impl TokenCall {
    /// Run the abort that the plugin gave for the call, as the host does after a cancel. It
    /// does nothing if the plugin gave none.
    pub async fn abort(&self) {
        self.abort.run().await;
    }
}

/// The serving object of a tokens entry. It panics if the entry has a different payload.
pub fn tokens_serving(entry: &Entry) -> Arc<dyn Serving<Tokens>> {
    match &entry.serving {
        EntryServing::Tokens(serving) => serving.clone(),
        other => panic!("the entry has the {} payload, not tokens", other.payload()),
    }
}

/// Make one token call with `request`, as a host does: split the request into the head and
/// one item in, copy the probe mark into the context, and keep the abort slot of the call.
pub async fn token_call(
    serving: &dyn Serving<Tokens>,
    request: PreprocessedRequest,
    context: Arc<dyn AsyncEngineContext>,
) -> Result<TokenCall, DynamoError> {
    let ctx = CallContext::new(context, None).with_probe(request.is_probe);
    token_call_with_context(serving, request, ctx).await
}

/// [`token_call`] with a context that the test made, for example one with metadata or with a
/// first-token sender.
pub async fn token_call_with_context(
    serving: &dyn Serving<Tokens>,
    request: PreprocessedRequest,
    ctx: CallContext,
) -> Result<TokenCall, DynamoError> {
    let abort = ctx.abort_slot();
    let (head, input) = TokenHead::split(request);
    let input = futures::stream::once(std::future::ready(input)).boxed();
    let ((), stream) = serving.call(head, input, ctx).await?;
    Ok(TokenCall { stream, abort })
}

// ---------------------------------------------------------------------------
// The connection interface: the conformance suite of a plugin.
// ---------------------------------------------------------------------------

/// What the tokens entry of a plugin serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConformanceMode {
    /// The entry generates tokens.
    Token,
    /// The entry has the role encode: one call gives one encoder result and no tokens.
    Encode,
}

/// Run the conformance suite against a plugin, through `connect`, `entries`, `call`, `lost`
/// and `close`. The suite plays the host: it connects under the time limit of the host and
/// uses the accept checks of the host.
///
/// It checks, in this order:
///
/// 1. `connect` gives a connection that a host accepts, with one tokens entry whose model id
///    is not empty and whose KV event sources have different data-parallel ranks.
/// 2. One call gives a well-formed stream: for [`ConformanceMode::Token`] it is not empty, it
///    has no error, exactly one terminal chunk is its last item, and the usage of the terminal
///    chunk counts the tokens of the stream; for [`ConformanceMode::Encode`] it is one `Stop`
///    chunk with an encoder result and no tokens.
/// 3. Eight calls at the same time all end.
/// 4. A call that is cancelled ends in 2 s with a `Cancelled` terminal chunk. The suite runs
///    the abort of the call, as a host does.
/// 5. `lost` did not resolve.
/// 6. `close` ends in its time limit, two times.
/// 7. A second `connect` gives the same data-parallel ranks, and `close` ends two times on
///    that connection, which served no call.
pub async fn run_plugin_conformance(
    plugin: &dyn EnginePlugin,
    target: &EngineTarget,
    mode: ConformanceMode,
) -> Result<(), ConformanceFailure> {
    let (connection, entry) = conformance_connection(plugin, target).await?;
    let model = entry.description.model.clone();
    let ranks = kv_event_ranks(&entry)?;
    let serving = tokens_serving(&entry);
    // The entry is not `Sync`: let it go before the first await.
    drop(entry);

    check_single_call(&*serving, &model, mode).await?;
    check_concurrent_calls(&*serving, &model, mode).await?;
    check_call_cancellation(&*serving, &model, mode, DEFAULT_CANCEL_DEADLINE).await?;

    if let Some(error) = connection.lost().now_or_never() {
        return Err(LostWhileServing(error.to_string()));
    }
    check_close(&*connection, "close").await?;
    check_close(&*connection, "the second close").await?;

    let (unused, entry) = conformance_connection(plugin, target).await?;
    let second_ranks = kv_event_ranks(&entry)?;
    drop(entry);
    if second_ranks != ranks {
        return Err(KvEventRanksChanged);
    }
    check_close(&*unused, "close of a connection that served no call").await?;
    check_close(
        &*unused,
        "the second close of a connection that served no call",
    )
    .await
}

/// Connect as a host does, and give the connection with the one tokens entry that a host
/// serves.
async fn conformance_connection(
    plugin: &dyn EnginePlugin,
    target: &EngineTarget,
) -> Result<(Box<dyn EngineConnection>, Entry), ConformanceFailure> {
    accept_plugin(plugin, target.host)
        .map_err(|rejection| ConnectionRejected(rejection.to_string()))?;
    let connection = connect_with_limit(plugin, target)
        .await
        .map_err(|error| ConnectFailed(error.to_string()))?;
    let entry = accept(target.host, connection.entries())
        .map_err(|rejection| ConnectionRejected(rejection.to_string()))?
        .served;
    if entry.description.model.is_empty() {
        return Err(EmptyModel);
    }
    Ok((connection, entry))
}

/// The data-parallel ranks of the KV event sources of the entry. An entry has one source for
/// each rank.
fn kv_event_ranks(entry: &Entry) -> Result<Vec<u32>, ConformanceFailure> {
    let ranks: Vec<u32> = entry.kv_events.iter().map(KvEventSource::dp_rank).collect();
    let unique: HashSet<u32> = ranks.iter().copied().collect();
    if unique.len() != ranks.len() {
        return Err(KvEventRanksNotUnique);
    }
    Ok(ranks)
}

fn conformance_request(model: &str, mode: ConformanceMode) -> PreprocessedRequest {
    match mode {
        ConformanceMode::Token => request(model),
        ConformanceMode::Encode => encode_request(model),
    }
}

async fn check_single_call(
    serving: &dyn Serving<Tokens>,
    model: &str,
    mode: ConformanceMode,
) -> Result<(), ConformanceFailure> {
    let request = conformance_request(model, mode);
    let expected_prompt = request.token_ids.len() as u32;
    let call = token_call(serving, request, mock_context())
        .await
        .map_err(|error| CallFailed(error.to_string()))?;
    let items = call.stream.collect().await;
    match mode {
        ConformanceMode::Token => validate_token_items(items),
        ConformanceMode::Encode => validate_encode_items(items, expected_prompt),
    }
}

async fn check_concurrent_calls(
    serving: &dyn Serving<Tokens>,
    model: &str,
    mode: ConformanceMode,
) -> Result<(), ConformanceFailure> {
    // The calls run on one task, so their polls interleave. That is enough to find state that
    // one call shares with a different call by mistake.
    const CONCURRENT: usize = 8;
    let calls = (0..CONCURRENT).map(|_| async {
        let request = conformance_request(model, mode);
        let expected_prompt = request.token_ids.len() as u32;
        let call = token_call(serving, request, mock_context())
            .await
            .map_err(|error| ConcurrentCallFailed(error.to_string()))?;
        let items: Vec<_> = call.stream.collect().await;
        match mode {
            ConformanceMode::Token if items.is_empty() => {
                Err(ConcurrentCallFailed("stream was empty".to_string()))
            }
            ConformanceMode::Token => Ok(()),
            ConformanceMode::Encode => validate_encode_items(items, expected_prompt),
        }
    });
    for result in futures::future::join_all(calls).await {
        result?;
    }
    Ok(())
}

async fn check_call_cancellation(
    serving: &dyn Serving<Tokens>,
    model: &str,
    mode: ConformanceMode,
    deadline: Duration,
) -> Result<(), ConformanceFailure> {
    // So many tokens that a plugin that does not read the cancel cannot end before the
    // deadline.
    const LONG_MAX_TOKENS: u32 = 10_000;

    let context = mock_context();
    let request = match mode {
        ConformanceMode::Token => request_with_max_tokens(model, Some(LONG_MAX_TOKENS)),
        ConformanceMode::Encode => encode_request(model),
    };
    let TokenCall { mut stream, abort } = token_call(serving, request, context.clone())
        .await
        .map_err(|error| CallFailed(error.to_string()))?;

    // Cancel before the first poll of the stream: its first read of the cancel sees it, so
    // the check does not depend on the speed of the engine.
    context.stop_generating();

    let items = tokio::time::timeout(deadline, async {
        let drain = async {
            let mut items = Vec::new();
            while let Some(item) = stream.next().await {
                items.push(item);
            }
            items
        };
        // A host runs the abort of a call after its cancel.
        let (items, ()) = tokio::join!(drain, abort.run());
        items
    })
    .await
    .map_err(|_| CancellationNotObserved { after: deadline })?;

    validate_cancelled_items(&items)
}

async fn check_close(
    connection: &dyn EngineConnection,
    call: &'static str,
) -> Result<(), ConformanceFailure> {
    tokio::time::timeout(CLOSE_LIMIT, connection.close())
        .await
        .map_err(|_| CloseNotEnded {
            call,
            after: CLOSE_LIMIT,
        })
}

// ---------------------------------------------------------------------------
// The connection interface: the fake plugin of the host tests.
// ---------------------------------------------------------------------------

/// The model id of an entry of a [`FakePlugin`], until the test sets a different one.
pub const FAKE_MODEL: &str = "fake-model";

/// The KV block size of a tokens entry of a [`FakePlugin`], in tokens, until the test sets a
/// different one.
pub const FAKE_KV_BLOCK_SIZE: u32 = 16;

/// What a [`FakePlugin`] did, in order: `connect` for each `connect` and `close` for each
/// `close`. A test can write its own events into the log, to see what came first.
pub type OrderLog = Arc<parking_lot::Mutex<Vec<&'static str>>>;

type DescriptionEdit = Arc<dyn Fn(&mut Description) + Send + Sync>;

#[derive(Clone)]
enum FakeKvSource {
    Zmq { endpoint: String, dp_rank: u32 },
    Pushed { dp_rank: u32 },
}

/// One entry of the connection that a [`FakePlugin`] gives. `connect` makes a new [`Entry`]
/// from it each time.
///
/// The description starts as a real plugin makes it: the model id [`FAKE_MODEL`], the worker
/// settings of the target, the shape one-in, many-out, and for a tokens entry the block size
/// [`FAKE_KV_BLOCK_SIZE`]. A frames entry has the endpoint name `frames` and a JSON entry has
/// `json`, so that they can be beside a tokens entry. [`describe`](Self::describe) changes it.
#[derive(Clone)]
pub struct FakeEntry {
    payload: PayloadKind,
    edits: Vec<DescriptionEdit>,
    readiness: Option<watch::Receiver<bool>>,
    kv_sources: Vec<FakeKvSource>,
}

impl FakeEntry {
    fn new(payload: PayloadKind) -> Self {
        Self {
            payload,
            edits: Vec::new(),
            readiness: None,
            kv_sources: Vec::new(),
        }
    }

    /// An entry with the tokens payload. Its calls follow the call controls of the plugin.
    pub fn tokens() -> Self {
        Self::new(PayloadKind::Tokens)
    }

    /// An entry with the frames payload. It refuses each call.
    pub fn frames() -> Self {
        Self::new(PayloadKind::Frames)
            .describe(|description| description.worker.endpoint = "frames".to_string())
    }

    /// An entry with the JSON payload. It refuses each call.
    pub fn json() -> Self {
        Self::new(PayloadKind::Json)
            .describe(|description| description.worker.endpoint = "json".to_string())
    }

    /// Change the description that `connect` makes. The edits run in the order of the calls,
    /// after the worker settings of the target are in the description.
    pub fn describe(mut self, edit: impl Fn(&mut Description) + Send + Sync + 'static) -> Self {
        self.edits.push(Arc::new(edit));
        self
    }

    /// Give the entry a readiness signal. The test keeps the sender.
    pub fn with_readiness(mut self, readiness: watch::Receiver<bool>) -> Self {
        self.readiness = Some(readiness);
        self
    }

    /// Add a KV event source that is a ZMQ socket of the engine.
    pub fn with_zmq_kv_events(mut self, endpoint: impl Into<String>, dp_rank: u32) -> Self {
        self.kv_sources.push(FakeKvSource::Zmq {
            endpoint: endpoint.into(),
            dp_rank,
        });
        self
    }

    /// Add a KV event source that the plugin pushes.
    /// [`FakePlugin::pushed_publishers`] counts the publishers that the host gave.
    pub fn with_pushed_kv_events(mut self, dp_rank: u32) -> Self {
        self.kv_sources.push(FakeKvSource::Pushed { dp_rank });
        self
    }

    fn build(&self, target: &EngineTarget, state: &Arc<FakeState>) -> Entry {
        let mut description = Description::new(FAKE_MODEL, target.worker.clone());
        description.shapes = Shapes::ONE_IN_MANY_OUT;
        if self.payload == PayloadKind::Tokens {
            description.tokens = Some(TokenDescription {
                kv_cache_block_size: Some(FAKE_KV_BLOCK_SIZE),
                ..TokenDescription::default()
            });
        }
        for edit in &self.edits {
            edit(&mut description);
        }

        let serving = match self.payload {
            PayloadKind::Tokens => EntryServing::Tokens(Arc::new(FakeServing {
                state: state.clone(),
            })),
            PayloadKind::Frames => EntryServing::Frames(Arc::new(NoCalls)),
            PayloadKind::Json => EntryServing::Json(Arc::new(NoCalls)),
        };
        let kv_events = self
            .kv_sources
            .iter()
            .map(|source| match source {
                FakeKvSource::Zmq { endpoint, dp_rank } => KvEventSource::Zmq {
                    endpoint: endpoint.clone(),
                    topic: String::new(),
                    dp_rank: *dp_rank,
                    image_token_id: None,
                    heartbeat_timeout: None,
                    idempotent_stores: false,
                },
                FakeKvSource::Pushed { dp_rank } => {
                    let state = state.clone();
                    KvEventSource::Push {
                        on_ready: Box::new(move |_publisher| {
                            state.pushed_publishers.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        }),
                        dp_rank: *dp_rank,
                    }
                }
            })
            .collect();
        let entry = Entry::new(description, serving).with_kv_events(kv_events);
        match &self.readiness {
            Some(readiness) => entry.with_readiness(readiness.clone()),
            None => entry,
        }
    }
}

/// What a test controls of a [`FakePlugin`], and what the fake counted.
struct FakeState {
    entries: parking_lot::Mutex<Vec<FakeEntry>>,
    order: OrderLog,

    // `connect`
    up: AtomicBool,
    connect_errors: parking_lot::Mutex<VecDeque<DynamoError>>,
    connect_hangs: watch::Sender<bool>,
    connect_times: parking_lot::Mutex<Vec<Instant>>,
    dropped_connects: AtomicUsize,
    last_target: parking_lot::Mutex<Option<EngineTarget>>,

    // The connection
    lost: watch::Sender<Option<DynamoError>>,
    lost_at_once: parking_lot::Mutex<Option<DynamoError>>,
    closes: AtomicUsize,
    close_hangs: AtomicBool,
    at_close: parking_lot::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    pushed_publishers: AtomicUsize,

    // The calls of a tokens entry
    stream_script: parking_lot::Mutex<Option<Vec<Result<LLMEngineOutput, DynamoError>>>>,
    refusal: parking_lot::Mutex<Option<DynamoError>>,
    stalls: AtomicBool,
    ignores_cancel: AtomicBool,
    hold: watch::Sender<bool>,
    held: AtomicUsize,
    served: AtomicUsize,
    aborts: AtomicUsize,
    last_token_ids: parking_lot::Mutex<Vec<u32>>,
    largest_cached_tokens: AtomicUsize,
}

/// A plugin whose engine is a script. The tests of the hosts use it in place of a real engine.
///
/// A clone is the same fake: the test gives one clone to the host and keeps one for the
/// controls. A new fake supports the two hosts, is up, and gives a connection with one tokens
/// entry. Each call of that entry gives one token and a `Stop` chunk.
///
/// The fake ignores the address of the target. For a host that connects to more than one
/// engine, make one fake for each address and join them with [`fake_plugin_by_address`].
///
/// # Controls
///
/// | Unit | Controls | What the fake counted |
/// |---|---|---|
/// | The plugin | [`with_hosts`](Self::with_hosts) | |
/// | `connect` | [`set_up`](Self::set_up), [`fail_next_connects`](Self::fail_next_connects), [`hang_connect`](Self::hang_connect), [`release_connect`](Self::release_connect) | [`connects`](Self::connects), [`connect_times`](Self::connect_times), [`dropped_connects`](Self::dropped_connects), [`last_target`](Self::last_target) |
/// | The connection | [`set_entries`](Self::set_entries), [`lose`](Self::lose), [`lose_new_connections`](Self::lose_new_connections), [`hang_close`](Self::hang_close), [`at_close`](Self::at_close) | [`closes`](Self::closes), [`order`](Self::order), [`pushed_publishers`](Self::pushed_publishers) |
/// | The calls | [`script_stream`](Self::script_stream), [`refuse_calls`](Self::refuse_calls), [`stall_calls`](Self::stall_calls), [`hold_calls`](Self::hold_calls), [`release_calls`](Self::release_calls), [`ignore_cancel`](Self::ignore_cancel) | [`served`](Self::served), [`held`](Self::held), [`aborts`](Self::aborts), [`last_token_ids`](Self::last_token_ids), [`largest_cached_tokens`](Self::largest_cached_tokens) |
#[derive(Clone)]
pub struct FakePlugin {
    hosts: Vec<HostKind>,
    state: Arc<FakeState>,
}

impl Default for FakePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl FakePlugin {
    /// A fake that supports the two hosts, is up, and has one tokens entry.
    pub fn new() -> Self {
        Self {
            hosts: vec![HostKind::Direct, HostKind::Sidecar],
            state: Arc::new(FakeState {
                entries: parking_lot::Mutex::new(vec![FakeEntry::tokens()]),
                order: OrderLog::default(),
                up: AtomicBool::new(true),
                connect_errors: Default::default(),
                connect_hangs: watch::Sender::new(false),
                connect_times: Default::default(),
                dropped_connects: AtomicUsize::new(0),
                last_target: Default::default(),
                lost: watch::Sender::new(None),
                lost_at_once: Default::default(),
                closes: AtomicUsize::new(0),
                close_hangs: AtomicBool::new(false),
                at_close: Default::default(),
                pushed_publishers: AtomicUsize::new(0),
                stream_script: Default::default(),
                refusal: Default::default(),
                stalls: AtomicBool::new(false),
                ignores_cancel: AtomicBool::new(false),
                hold: watch::Sender::new(false),
                held: AtomicUsize::new(0),
                served: AtomicUsize::new(0),
                aborts: AtomicUsize::new(0),
                last_token_ids: Default::default(),
                largest_cached_tokens: AtomicUsize::new(0),
            }),
        }
    }

    /// Set the hosts that the plugin lists.
    pub fn with_hosts(mut self, hosts: impl IntoIterator<Item = HostKind>) -> Self {
        self.hosts = hosts.into_iter().collect();
        self
    }

    /// Set the entries of each connection that `connect` gives from now on.
    pub fn with_entries(self, entries: impl IntoIterator<Item = FakeEntry>) -> Self {
        self.set_entries(entries);
        self
    }
}

/// The controls of `connect`.
impl FakePlugin {
    /// Set if the engine is up. While it is down, `connect` gives an error with the class
    /// cannot connect.
    pub fn set_up(&self, up: bool) {
        self.state.up.store(up, Ordering::SeqCst);
    }

    /// Script the next `connect` calls: each one takes the first error that is left and fails
    /// with it. When no error is left, `connect` follows [`set_up`](Self::set_up) again.
    pub fn fail_next_connects(&self, errors: impl IntoIterator<Item = DynamoError>) {
        self.state.connect_errors.lock().extend(errors);
    }

    /// Make each `connect` wait until [`release_connect`](Self::release_connect). It reads the
    /// script and the up flag after the wait.
    pub fn hang_connect(&self) {
        self.state.connect_hangs.send_replace(true);
    }

    /// Let each `connect` that waits go on, and each later one.
    pub fn release_connect(&self) {
        self.state.connect_hangs.send_replace(false);
    }

    /// The number of `connect` calls.
    pub fn connects(&self) -> usize {
        self.state.connect_times.lock().len()
    }

    /// The time of each `connect` call, on the clock of tokio.
    pub fn connect_times(&self) -> Vec<Instant> {
        self.state.connect_times.lock().clone()
    }

    /// The number of `connect` calls that the host dropped before they returned.
    pub fn dropped_connects(&self) -> usize {
        self.state.dropped_connects.load(Ordering::SeqCst)
    }

    /// The target of the last `connect` call.
    pub fn last_target(&self) -> Option<EngineTarget> {
        self.state.last_target.lock().clone()
    }
}

/// The controls of the connection.
impl FakePlugin {
    /// Set the entries of each connection that `connect` gives from now on: none, one or
    /// more, with each payload.
    pub fn set_entries(&self, entries: impl IntoIterator<Item = FakeEntry>) {
        *self.state.entries.lock() = entries.into_iter().collect();
    }

    /// Lose each connection that `connect` gave before now: its `lost` resolves with `error`.
    pub fn lose(&self, error: DynamoError) {
        self.state.lost.send_replace(Some(error));
    }

    /// With an error: each connection that `connect` gives from now on is lost at once, with
    /// that error. With `None`: a new connection is lost only by [`lose`](Self::lose).
    pub fn lose_new_connections(&self, error: Option<DynamoError>) {
        *self.state.lost_at_once.lock() = error;
    }

    /// Make each `close` from now on never return.
    pub fn hang_close(&self) {
        self.state.close_hangs.store(true, Ordering::SeqCst);
    }

    /// Run `hook` at the start of each `close`, so that a test can read the state of the host
    /// at that time.
    pub fn at_close(&self, hook: impl Fn() + Send + Sync + 'static) {
        *self.state.at_close.lock() = Some(Arc::new(hook));
    }

    /// The number of `close` calls, on all the connections of the fake.
    pub fn closes(&self) -> usize {
        self.state.closes.load(Ordering::SeqCst)
    }

    /// The events of the order log until now.
    pub fn order(&self) -> Vec<&'static str> {
        self.state.order.lock().clone()
    }

    /// The order log, for a test that writes its own events into it.
    pub fn order_log(&self) -> OrderLog {
        self.state.order.clone()
    }

    /// The number of publishers that the host gave to the pushed KV event sources.
    pub fn pushed_publishers(&self) -> usize {
        self.state.pushed_publishers.load(Ordering::SeqCst)
    }
}

/// The controls of the calls of a tokens entry.
impl FakePlugin {
    /// Set the items of the stream out of each call from now on. With no script a call gives
    /// one token chunk for each token that the request asks for (`max_tokens`, or one), then
    /// a `Stop` chunk. An `Err` item ends the stream.
    pub fn script_stream(
        &self,
        items: impl IntoIterator<Item = Result<LLMEngineOutput, DynamoError>>,
    ) {
        *self.state.stream_script.lock() = Some(items.into_iter().collect());
    }

    /// With an error: each call from now on fails with it before its stream. With `None`: the
    /// fake takes calls again.
    pub fn refuse_calls(&self, error: Option<DynamoError>) {
        *self.state.refusal.lock() = error;
    }

    /// Set if `call` never returns.
    pub fn stall_calls(&self, stalls: bool) {
        self.state.stalls.store(stalls, Ordering::SeqCst);
    }

    /// Hold each call that starts from now on: its stream gives no item until
    /// [`release_calls`](Self::release_calls). A held call that is cancelled ends with a
    /// `Cancelled` chunk. A release request of an encoder result is not held: an engine
    /// answers it while its other calls are open.
    pub fn hold_calls(&self) {
        self.state.hold.send_replace(true);
    }

    /// Let the held calls go on, and hold no later call.
    pub fn release_calls(&self) {
        self.state.hold.send_replace(false);
    }

    /// Set if the stream out of a call does not read the cancel of its context. An engine
    /// that reads it ends the stream with a `Cancelled` chunk.
    pub fn ignore_cancel(&self, ignores: bool) {
        self.state.ignores_cancel.store(ignores, Ordering::SeqCst);
    }

    /// The number of calls that the fake took and did not hold.
    pub fn served(&self) -> usize {
        self.state.served.load(Ordering::SeqCst)
    }

    /// The number of calls that are on hold now.
    pub fn held(&self) -> usize {
        self.state.held.load(Ordering::SeqCst)
    }

    /// The number of times that the host ran the abort of a call.
    pub fn aborts(&self) -> usize {
        self.state.aborts.load(Ordering::SeqCst)
    }

    /// The token IDs of the last call that the fake took.
    pub fn last_token_ids(&self) -> Vec<u32> {
        self.state.last_token_ids.lock().clone()
    }

    /// The most prompt tokens that the router counted as cached for a call that the fake took.
    pub fn largest_cached_tokens(&self) -> usize {
        self.state.largest_cached_tokens.load(Ordering::SeqCst)
    }
}

/// Adds one to a count when it is dropped, unless [`disarm`](Self::disarm) came first.
struct CountDrop<'a> {
    count: &'a AtomicUsize,
    armed: bool,
}

impl CountDrop<'_> {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CountDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[async_trait]
impl EnginePlugin for FakePlugin {
    fn hosts(&self) -> &[HostKind] {
        &self.hosts
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        let state = &self.state;
        state.order.lock().push("connect");
        state.connect_times.lock().push(Instant::now());
        *state.last_target.lock() = Some(target.clone());

        let mut dropped = CountDrop {
            count: &state.dropped_connects,
            armed: true,
        };
        let mut hangs = state.connect_hangs.subscribe();
        // The sender is in the state, so the wait has no error.
        let _ = hangs.wait_for(|hangs| !*hangs).await;
        dropped.disarm();

        if let Some(error) = state.connect_errors.lock().pop_front() {
            return Err(error);
        }
        if !state.up.load(Ordering::SeqCst) {
            return Err(cannot_connect("the fake engine is down"));
        }
        let entries = state.entries.lock().clone();
        Ok(Box::new(FakeConnection {
            entries: EntryList::new(
                entries
                    .iter()
                    .map(|entry| entry.build(target, state))
                    .collect(),
            ),
            // A new receiver has seen the value of now: a loss before this `connect` is not a
            // loss of this connection.
            lost: state.lost.subscribe(),
            lost_at_once: state.lost_at_once.lock().clone(),
            state: state.clone(),
        }))
    }
}

struct FakeConnection {
    state: Arc<FakeState>,
    entries: EntryList,
    lost: watch::Receiver<Option<DynamoError>>,
    lost_at_once: Option<DynamoError>,
}

#[async_trait]
impl EngineConnection for FakeConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn lost(&self) -> DynamoError {
        if let Some(error) = &self.lost_at_once {
            return error.clone();
        }
        let mut lost = self.lost.clone();
        loop {
            // The sender is in the state, so the wait has no error.
            let _ = lost.changed().await;
            if let Some(error) = lost.borrow_and_update().clone() {
                return error;
            }
        }
    }

    async fn close(&self) {
        self.state.closes.fetch_add(1, Ordering::SeqCst);
        self.state.order.lock().push("close");
        let hook = self.state.at_close.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
        if self.state.close_hangs.load(Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
    }
}

/// A serving object that refuses each call: the frames and the JSON entries of the fake.
struct NoCalls;

#[async_trait]
impl<P: Payload> Serving<P> for NoCalls {
    async fn call(
        &self,
        _head: P::Head,
        _input: ItemStream<P::In>,
        _ctx: CallContext,
    ) -> Result<(P::ReplyHead, ReplyStream<P::Out>), DynamoError> {
        Err(invalid_argument("the fake plugin serves token calls only"))
    }
}

/// Counts one call on hold until it is dropped.
struct HeldCall(Arc<FakeState>);

impl HeldCall {
    fn new(state: &Arc<FakeState>) -> Self {
        state.held.fetch_add(1, Ordering::SeqCst);
        Self(state.clone())
    }
}

impl Drop for HeldCall {
    fn drop(&mut self) {
        self.0.held.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The serving object of a tokens entry of the fake.
struct FakeServing {
    state: Arc<FakeState>,
}

#[async_trait]
impl Serving<Tokens> for FakeServing {
    async fn call(
        &self,
        head: TokenHead,
        mut input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        let state = &self.state;
        let request = head.join_first(&mut input).await?;
        if let Some(error) = state.refusal.lock().clone() {
            return Err(error);
        }
        if state.stalls.load(Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }

        *state.last_token_ids.lock() = request.token_ids.to_vec();
        if let Some(cached) = request.tracker.as_ref().and_then(|t| t.cached_tokens()) {
            state
                .largest_cached_tokens
                .fetch_max(cached, Ordering::SeqCst);
        }
        let abort_state = state.clone();
        ctx.on_abort(move || {
            abort_state.aborts.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        });

        let items: Box<dyn Iterator<Item = Result<LLMEngineOutput, DynamoError>> + Send> =
            match state.stream_script.lock().clone() {
                Some(items) => Box::new(items.into_iter()),
                None => {
                    let tokens = request.stop_conditions.max_tokens.unwrap_or(1);
                    Box::new(
                        (1..=tokens)
                            .map(|id| Ok(chunk::token(id)))
                            .chain(std::iter::once(Ok(LLMEngineOutput::stop()))),
                    )
                }
            };
        let hold = *state.hold.borrow() && !request.is_encoder_result_release();
        let held = hold.then(|| HeldCall::new(state));
        if held.is_none() {
            state.served.fetch_add(1, Ordering::SeqCst);
        }
        let mut release = state.hold.subscribe();
        let reads_cancel = !state.ignores_cancel.load(Ordering::SeqCst);
        let context = ctx.inner_arc();

        let stream = async_stream::stream! {
            if let Some(held) = held {
                tokio::select! {
                    // The sender is in the state, so the wait has no error.
                    _ = async { let _ = release.wait_for(|hold| !*hold).await; } => {}
                    _ = context.stopped(), if reads_cancel => {}
                }
                drop(held);
            }
            for item in items {
                if reads_cancel && context.is_stopped() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                let ends = item.is_err();
                yield item;
                if ends {
                    return;
                }
            }
        };
        Ok(((), Box::pin(stream)))
    }
}

/// Join one [`FakePlugin`] for each address into one plugin: `connect` goes to the fake of
/// the first address of the target. An address with no fake gives an invalid-argument error.
pub fn fake_plugin_by_address<A: Into<String>>(
    fakes: impl IntoIterator<Item = (A, FakePlugin)>,
) -> Arc<dyn EnginePlugin> {
    Arc::new(FakePluginByAddress {
        fakes: fakes
            .into_iter()
            .map(|(address, fake)| (address.into(), fake))
            .collect(),
    })
}

struct FakePluginByAddress {
    fakes: HashMap<String, FakePlugin>,
}

#[async_trait]
impl EnginePlugin for FakePluginByAddress {
    fn hosts(&self) -> &[HostKind] {
        &[HostKind::Direct, HostKind::Sidecar]
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        match self.fakes.get(target.url()) {
            Some(fake) => fake.connect(target).await,
            None => Err(invalid_argument(format!(
                "no fake engine at '{}'",
                target.url()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        EngineConfig, LLMEngineOutput, LLMEngineOutputExt, PreprocessedRequest, usage,
    };
    use crate::error::DynamoError;
    use async_trait::async_trait;
    use futures::stream::BoxStream;

    /// Minimal engine that opts out of everything except `start`/`cleanup`
    /// and a custom `setup_metrics`. Other trait methods that
    /// `check_setup_metrics` doesn't touch are stubbed with `unreachable!`.
    struct ConfigurableMetricsEngine {
        dp_ranks: Vec<u32>,
    }

    #[async_trait]
    impl LLMEngine for ConfigurableMetricsEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig {
                model: "mock".to_string(),
                ..EngineConfig::default()
            })
        }
        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!()
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
        async fn setup_metrics(
            &self,
            _ctx: crate::engine::MetricsCtx<'_>,
        ) -> Result<crate::engine::MetricsBindings, DynamoError> {
            Ok(crate::engine::MetricsBindings {
                dp_ranks: self.dp_ranks.clone(),
                on_publisher_ready: None,
            })
        }
    }

    /// Engines that opt out entirely (returning an empty `dp_ranks`) are
    /// acceptable — opt-out is the default.
    #[tokio::test]
    async fn check_setup_metrics_accepts_opt_out() {
        let engine = ConfigurableMetricsEngine { dp_ranks: vec![] };
        let result = check_setup_metrics(&engine).await;
        assert!(result.is_ok(), "opt-out should pass: {:?}", result);
    }

    /// Engines declaring a non-empty rank set pass when stable across calls.
    #[tokio::test]
    async fn check_setup_metrics_accepts_stable_ranks() {
        let engine = ConfigurableMetricsEngine {
            dp_ranks: vec![0, 1, 2],
        };
        assert!(check_setup_metrics(&engine).await.is_ok());
    }

    #[derive(Clone, Copy)]
    enum EncodeMockResponse {
        Valid,
        MissingEncoderResult,
        WrongCount,
        WrongFinish,
        Tokens,
        BadUsage,
        Empty,
    }

    struct EncodeConformanceMock {
        response: EncodeMockResponse,
        honor_cancel: bool,
    }

    fn encode_mock(response: EncodeMockResponse) -> EncodeConformanceMock {
        EncodeConformanceMock {
            response,
            honor_cancel: true,
        }
    }

    fn valid_encode_chunk() -> LLMEngineOutput {
        LLMEngineOutput::encode_terminal(serde_json::Map::from_iter([(
            "handle".to_string(),
            serde_json::json!("sample-encoder:test"),
        )]))
    }

    #[async_trait]
    impl LLMEngine for EncodeConformanceMock {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig {
                model: "encode-mock".to_string(),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            request: PreprocessedRequest,
            ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            assert!(
                request
                    .multi_modal_data
                    .as_ref()
                    .is_some_and(|data| !data.is_empty()),
                "encode conformance request must contain multi_modal_data"
            );
            assert_eq!(
                request.mm_processor_kwargs,
                Some(serde_json::json!({ "min_pixels": 64 })),
                "encode conformance request must contain mm_processor_kwargs"
            );
            let chunks = match self.response {
                EncodeMockResponse::Valid => vec![Ok(valid_encode_chunk())],
                EncodeMockResponse::MissingEncoderResult => vec![Ok(LLMEngineOutput::stop())],
                EncodeMockResponse::WrongCount => {
                    vec![Ok(valid_encode_chunk()), Ok(valid_encode_chunk())]
                }
                EncodeMockResponse::WrongFinish => {
                    let mut chunk = valid_encode_chunk();
                    chunk.finish_reason = Some(FinishReason::Length);
                    vec![Ok(chunk)]
                }
                EncodeMockResponse::Tokens => {
                    let mut chunk = valid_encode_chunk();
                    chunk.token_ids = vec![1];
                    vec![Ok(chunk)]
                }
                EncodeMockResponse::BadUsage => {
                    vec![Ok(valid_encode_chunk().with_usage(usage(3, 1)))]
                }
                EncodeMockResponse::Empty => vec![],
            };
            let honor_cancel = self.honor_cancel;
            let ctx = ctx.inner_arc();
            Ok(Box::pin(async_stream::stream! {
                if honor_cancel && ctx.is_stopped() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                for chunk in chunks {
                    yield chunk;
                }
            }))
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn encode_mock_without_usage_satisfies_conformance() {
        run_encode_conformance(|| encode_mock(EncodeMockResponse::Valid))
            .await
            .expect("encode conformance");
    }

    #[tokio::test]
    async fn encode_conformance_rejects_missing_encoder_result() {
        let result =
            run_encode_conformance(|| encode_mock(EncodeMockResponse::MissingEncoderResult)).await;
        assert!(
            matches!(result, Err(EncoderResultExpectedObject)),
            "expected EncoderResultExpectedObject, got {result:?}"
        );
    }

    #[tokio::test]
    async fn encode_conformance_rejects_wrong_chunk_count() {
        let engine = encode_mock(EncodeMockResponse::WrongCount);
        let result = check_encode_generate(&engine, "encode-mock").await;
        assert!(matches!(result, Err(EncodeChunkCount { count: 2 })));
    }

    #[tokio::test]
    async fn encode_conformance_rejects_wrong_finish_reason() {
        let engine = encode_mock(EncodeMockResponse::WrongFinish);
        let result = check_encode_generate(&engine, "encode-mock").await;
        assert!(matches!(result, Err(EncodeTerminalExpected)));
    }

    #[tokio::test]
    async fn encode_conformance_rejects_generated_tokens() {
        let engine = encode_mock(EncodeMockResponse::Tokens);
        let result = check_encode_generate(&engine, "encode-mock").await;
        assert!(matches!(result, Err(EncodeTokensNotEmpty { count: 1 })));
    }

    #[tokio::test]
    async fn encode_conformance_rejects_inconsistent_usage() {
        let engine = encode_mock(EncodeMockResponse::BadUsage);
        let result = check_encode_generate(&engine, "encode-mock").await;
        assert!(matches!(result, Err(EncodeUsageMismatch { .. })));
    }

    #[tokio::test]
    async fn encode_conformance_rejects_ignored_cancellation() {
        let engine = EncodeConformanceMock {
            response: EncodeMockResponse::Valid,
            honor_cancel: false,
        };
        let result = check_cancellation(
            &engine,
            "encode-mock",
            LlmConformanceMode::Encode,
            Duration::from_millis(150),
        )
        .await;
        assert!(matches!(result, Err(CancellationIgnored)));
    }

    #[tokio::test]
    async fn encode_conformance_validates_concurrent_streams() {
        let engine = encode_mock(EncodeMockResponse::Empty);
        let result =
            check_concurrent_generates(&engine, "encode-mock", LlmConformanceMode::Encode).await;
        assert!(matches!(result, Err(EncodeChunkCount { count: 0 })));
    }

    /// Minimal `RawEngine` for exercising the raw conformance kit itself.
    /// With `honor_cancel = false`, `generate` ignores `is_stopped()` so the
    /// cancellation check can be shown to have teeth.
    struct RawConformanceMock {
        honor_cancel: bool,
    }

    #[async_trait]
    impl RawEngine for RawConformanceMock {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig {
                model: "raw-mock".to_string(),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            request: serde_json::Value,
            context: GenerateContext,
        ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
        {
            let steps = request.get("steps").and_then(|v| v.as_u64()).unwrap_or(2);
            let honor = self.honor_cancel;
            let ctx = context.inner_arc();
            Ok(Box::pin(async_stream::stream! {
                for i in 0..steps {
                    if honor && ctx.is_stopped() {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                    yield Ok(serde_json::json!({ "progress": i }));
                }
                yield Ok(serde_json::json!({ "data": [{ "url": "data:," }] }));
            }))
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn raw_mock_satisfies_conformance() {
        run_raw_conformance(|| RawConformanceMock { honor_cancel: true })
            .await
            .expect("raw conformance");
    }

    #[tokio::test]
    async fn raw_conformance_flags_ignored_cancellation() {
        // An engine that never checks is_stopped() can't drain LONG_STEPS
        // within the deadline, so the cancellation check must fail.
        let engine = RawConformanceMock {
            honor_cancel: false,
        };
        let result = check_cancellation_raw(&engine, Duration::from_millis(150)).await;
        assert!(
            matches!(result, Err(CancellationNotObserved { .. })),
            "expected CancellationNotObserved, got {result:?}"
        );
    }
}

#[cfg(test)]
mod plugin_kit_tests {
    use super::*;
    use crate::connection::JsonHead;
    use crate::engine::{LLMEngineOutputExt, usage};
    use crate::error::{BackendError, ErrorType, engine_shutdown, worker_unavailable};
    use crate::host::accept::{NO_ENTRIES, is_configuration_error};
    use crate::worker::WorkerConfig;

    const ADDRESS: &str = "http://127.0.0.1:30001";

    fn fake_target(host: HostKind) -> EngineTarget {
        EngineTarget::new(ADDRESS, host, WorkerConfig::default())
    }

    async fn fake_connection(fake: &FakePlugin) -> Box<dyn EngineConnection> {
        fake.connect(&fake_target(HostKind::Sidecar))
            .await
            .expect("the fake engine is up")
    }

    async fn connect_error(fake: &FakePlugin) -> DynamoError {
        fake.connect(&fake_target(HostKind::Sidecar))
            .await
            .err()
            .expect("connect gives an error")
    }

    /// The serving object of the first entry of a new connection.
    async fn fake_serving(fake: &FakePlugin) -> Arc<dyn Serving<Tokens>> {
        tokens_serving(&fake_connection(fake).await.entries()[0])
    }

    /// Make one call and give the items of its stream.
    async fn call_items(
        serving: &dyn Serving<Tokens>,
        request: PreprocessedRequest,
        context: Arc<dyn AsyncEngineContext>,
    ) -> Vec<Result<LLMEngineOutput, DynamoError>> {
        let call = token_call(serving, request, context)
            .await
            .expect("the fake takes the call");
        call.stream.collect().await
    }

    fn token_ids(items: &[Result<LLMEngineOutput, DynamoError>]) -> Vec<u32> {
        items
            .iter()
            .flat_map(|item| {
                item.as_ref()
                    .expect("an item with no error")
                    .token_ids
                    .clone()
            })
            .collect()
    }

    fn finish_reason(items: &[Result<LLMEngineOutput, DynamoError>]) -> Option<FinishReason> {
        items
            .last()
            .and_then(|item| item.as_ref().ok())
            .and_then(|chunk| chunk.finish_reason.clone())
    }

    fn encode_result_chunk() -> LLMEngineOutput {
        LLMEngineOutput::encode_terminal(serde_json::Map::from_iter([(
            "handle".to_string(),
            serde_json::json!("fake-encoder:1"),
        )]))
    }

    /// Let the tasks that the test started run.
    async fn let_tasks_run() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    // --- The fake plugin: `connect` ---

    #[tokio::test]
    async fn a_new_fake_supports_the_two_hosts_and_gives_one_tokens_entry() {
        let fake = FakePlugin::new();
        assert_eq!(fake.hosts(), [HostKind::Direct, HostKind::Sidecar]);
        assert_eq!(fake.connects(), 0);
        assert!(fake.last_target().is_none());

        let mut target = fake_target(HostKind::Direct).with_instance_id(7);
        target.worker.namespace = "test-namespace".to_string();
        let connection = fake.connect(&target).await.unwrap();

        let entries = connection.entries();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry.serving.payload(), PayloadKind::Tokens);
        assert_eq!(entry.description.model, FAKE_MODEL);
        assert_eq!(entry.description.shapes, Shapes::ONE_IN_MANY_OUT);
        assert_eq!(
            entry.description.worker.namespace, "test-namespace",
            "the description has the worker settings of the target"
        );
        let tokens = entry.description.tokens.as_ref().expect("the token facts");
        assert_eq!(tokens.kv_cache_block_size, Some(FAKE_KV_BLOCK_SIZE));
        assert!(entry.readiness.is_none());
        assert!(entry.kv_events.is_empty());
        assert!(
            connection.entries().is_empty(),
            "a connection gives its entries one time"
        );

        let seen = fake.last_target().expect("the target of connect");
        assert_eq!(seen.url(), ADDRESS);
        assert_eq!(seen.host, HostKind::Direct);
        assert_eq!(seen.instance_id, 7);
        assert_eq!(fake.connects(), 1);
    }

    #[tokio::test]
    async fn the_fake_lists_the_hosts_that_the_test_sets() {
        let fake = FakePlugin::new().with_hosts([HostKind::Sidecar]);
        assert_eq!(fake.hosts(), [HostKind::Sidecar]);
        assert_eq!(FakePlugin::default().hosts().len(), 2);
    }

    #[tokio::test]
    async fn a_clone_is_the_same_fake() {
        let fake = FakePlugin::new();
        let controls = fake.clone();

        controls.set_up(false);

        assert!(fake.connect(&fake_target(HostKind::Sidecar)).await.is_err());
        assert_eq!(controls.connects(), 1);
    }

    #[tokio::test]
    async fn connect_follows_the_script_and_then_the_up_flag() {
        let fake = FakePlugin::new();
        let target = fake_target(HostKind::Sidecar);

        fake.fail_next_connects([
            invalid_argument("the engine has the wrong version"),
            worker_unavailable("the engine loads its model"),
        ]);
        let first = connect_error(&fake).await;
        assert!(is_configuration_error(&first));
        assert_eq!(first.message(), "the engine has the wrong version");
        let second = connect_error(&fake).await;
        assert_eq!(second.error_type(), ErrorType::WorkerUnavailable);
        assert!(
            fake.connect(&target).await.is_ok(),
            "the script is at its end"
        );

        fake.set_up(false);
        let down = connect_error(&fake).await;
        assert_eq!(
            down.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        assert_eq!(down.message(), "the fake engine is down");

        fake.set_up(true);
        assert!(fake.connect(&target).await.is_ok());
        assert_eq!(fake.connects(), 5);
        assert_eq!(fake.dropped_connects(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_fake_records_the_time_of_each_connect() {
        let fake = FakePlugin::new();

        fake_connection(&fake).await;
        tokio::time::sleep(Duration::from_secs(5)).await;
        fake_connection(&fake).await;

        let times = fake.connect_times();
        assert_eq!(times.len(), 2);
        assert_eq!((times[1] - times[0]).as_secs(), 5);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connect_that_hangs_waits_for_the_release() {
        let fake = FakePlugin::new();
        let target = fake_target(HostKind::Sidecar);
        fake.hang_connect();

        // A host that stops the wait drops the future of `connect`.
        let stopped = tokio::time::timeout(Duration::from_secs(1), fake.connect(&target)).await;
        assert!(stopped.is_err());
        assert_eq!(fake.dropped_connects(), 1);

        let waiting = tokio::spawn({
            let fake = fake.clone();
            async move { fake.connect(&target).await.is_ok() }
        });
        let_tasks_run().await;
        assert!(!waiting.is_finished());

        fake.release_connect();
        assert!(waiting.await.unwrap());
        assert_eq!(fake.connects(), 2);
        assert_eq!(
            fake.dropped_connects(),
            1,
            "a connect that returned is not a dropped connect"
        );
    }

    // --- The fake plugin: the connection ---

    #[tokio::test]
    async fn the_test_sets_the_entries_of_the_next_connections() {
        let fake = FakePlugin::new().with_entries([]);
        assert!(fake_connection(&fake).await.entries().is_empty());

        fake.set_entries([FakeEntry::tokens(), FakeEntry::frames(), FakeEntry::json()]);
        let entries = fake_connection(&fake).await.entries();

        let payloads: Vec<PayloadKind> = entries.iter().map(|e| e.serving.payload()).collect();
        assert_eq!(
            payloads,
            [PayloadKind::Tokens, PayloadKind::Frames, PayloadKind::Json]
        );
        let endpoints: Vec<&str> = entries
            .iter()
            .map(|entry| entry.description.endpoint_name())
            .collect();
        assert_eq!(
            endpoints,
            [WorkerConfig::default().endpoint.as_str(), "frames", "json"]
        );
        assert!(entries[0].description.tokens.is_some());
        assert!(entries[1].description.tokens.is_none());
    }

    #[tokio::test]
    async fn an_entry_that_is_not_a_tokens_entry_refuses_each_call() {
        let fake = FakePlugin::new().with_entries([FakeEntry::json()]);
        let entries = fake_connection(&fake).await.entries();
        let EntryServing::Json(serving) = &entries[0].serving else {
            panic!("the entry has the JSON payload");
        };

        let head = JsonHead {
            model: FAKE_MODEL.to_string(),
        };
        let input = futures::stream::empty().boxed();
        let error = serving
            .call(head, input, CallContext::new(mock_context(), None))
            .await
            .err()
            .expect("the call is refused");

        assert_eq!(error.message(), "the fake plugin serves token calls only");
    }

    #[tokio::test]
    async fn describe_changes_the_description_in_the_order_of_the_edits() {
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens()
            .describe(|description| description.model = "first".to_string())
            .describe(|description| description.model.push_str("-second"))
            .describe(|description| description.tokens = None)]);

        let entries = fake_connection(&fake).await.entries();

        assert_eq!(entries[0].description.model, "first-second");
        assert!(entries[0].description.tokens.is_none());
    }

    #[tokio::test]
    async fn an_entry_has_the_readiness_and_the_kv_event_sources_that_the_test_gives() {
        let (ready, readiness) = watch::channel(false);
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens()
            .with_readiness(readiness)
            .with_zmq_kv_events("tcp://127.0.0.1:5557", 0)
            .with_pushed_kv_events(1)]);

        let entry = fake_connection(&fake).await.entries().remove(0);

        let readiness = entry.readiness.as_ref().expect("the readiness signal");
        assert!(!*readiness.borrow());
        ready.send(true).unwrap();
        assert!(*readiness.borrow());

        assert_eq!(entry.kv_events.len(), 2);
        assert!(matches!(
            &entry.kv_events[0],
            KvEventSource::Zmq { endpoint, dp_rank: 0, .. } if endpoint == "tcp://127.0.0.1:5557"
        ));
        assert!(matches!(
            &entry.kv_events[1],
            KvEventSource::Push { dp_rank: 1, .. }
        ));
        assert_eq!(fake.pushed_publishers(), 0, "no host gave a publisher");
    }

    #[tokio::test]
    async fn lose_ends_the_connections_that_connect_gave_before_it() {
        let fake = FakePlugin::new();
        let first = fake_connection(&fake).await;
        assert!(first.lost().now_or_never().is_none());

        fake.lose(engine_shutdown("the engine stopped"));

        let error = first.lost().now_or_never().expect("the connection is lost");
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert_eq!(error.message(), "the engine stopped");
        assert!(
            first.lost().now_or_never().is_some(),
            "a lost connection stays lost"
        );

        let second = fake_connection(&fake).await;
        assert!(
            second.lost().now_or_never().is_none(),
            "a loss before connect is not a loss of the new connection"
        );
    }

    #[tokio::test]
    async fn a_new_connection_is_lost_at_once_when_the_test_says_so() {
        let fake = FakePlugin::new();
        fake.lose_new_connections(Some(engine_shutdown("the engine stopped again")));

        let lost = fake_connection(&fake).await;
        let error = lost.lost().now_or_never().expect("the connection is lost");
        assert_eq!(error.message(), "the engine stopped again");

        fake.lose_new_connections(None);
        let kept = fake_connection(&fake).await;
        assert!(kept.lost().now_or_never().is_none());
        assert!(lost.lost().now_or_never().is_some());
    }

    #[tokio::test]
    async fn the_order_log_has_each_connect_and_each_close() {
        let fake = FakePlugin::new();
        let connection = fake_connection(&fake).await;
        assert_eq!(fake.closes(), 0);

        fake.order_log().lock().push("the test");
        connection.close().await;
        connection.close().await;

        assert_eq!(fake.closes(), 2);
        assert_eq!(fake.order(), ["connect", "the test", "close", "close"]);
    }

    #[tokio::test]
    async fn the_hook_of_the_test_runs_at_the_start_of_each_close() {
        let fake = FakePlugin::new();
        let connection = fake_connection(&fake).await;
        let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let record = seen.clone();
        let counts = fake.clone();
        fake.at_close(move || record.lock().push(counts.closes()));

        connection.close().await;
        connection.close().await;

        assert_eq!(*seen.lock(), [1, 2]);
        // The hook holds a clone of the fake: take it out.
        fake.at_close(|| {});
    }

    #[tokio::test(start_paused = true)]
    async fn a_close_that_hangs_does_not_return() {
        let fake = FakePlugin::new();
        let connection = fake_connection(&fake).await;
        fake.hang_close();

        let closed = tokio::time::timeout(Duration::from_secs(3600), connection.close()).await;

        assert!(closed.is_err());
        assert_eq!(fake.closes(), 1);
    }

    // --- The fake plugin: the calls ---

    #[tokio::test]
    async fn a_call_gives_one_chunk_for_each_token_and_then_a_stop_chunk() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;

        let one = request_with_max_tokens(FAKE_MODEL, None);
        let items = call_items(&*serving, one, mock_context()).await;
        assert_eq!(token_ids(&items), [1]);
        assert_eq!(finish_reason(&items), Some(FinishReason::Stop));

        let mut three = request_with_max_tokens(FAKE_MODEL, Some(3));
        three.token_ids = vec![7, 8, 9, 10].into();
        let items = call_items(&*serving, three, mock_context()).await;
        assert_eq!(items.len(), 4);
        assert_eq!(token_ids(&items), [1, 2, 3]);
        assert_eq!(finish_reason(&items), Some(FinishReason::Stop));

        assert_eq!(fake.served(), 2);
        assert_eq!(fake.last_token_ids(), [7, 8, 9, 10]);
        assert_eq!((fake.held(), fake.aborts()), (0, 0));
    }

    #[tokio::test]
    async fn a_scripted_stream_ends_at_its_first_error() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.script_stream([
            Ok(chunk::token(40)),
            Err(engine_shutdown("the engine stopped in the stream")),
            Ok(LLMEngineOutput::stop()),
        ]);

        let items = call_items(&*serving, request(FAKE_MODEL), mock_context()).await;

        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap().token_ids, [40]);
        let error = items[1].as_ref().unwrap_err();
        assert_eq!(error.message(), "the engine stopped in the stream");
    }

    #[tokio::test]
    async fn a_refused_call_fails_before_its_stream() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.refuse_calls(Some(worker_unavailable("the engine is full")));

        let error = token_call(&*serving, request(FAKE_MODEL), mock_context())
            .await
            .err()
            .expect("the call is refused");
        assert_eq!(error.error_type(), ErrorType::WorkerUnavailable);
        assert_eq!(error.message(), "the engine is full");
        assert_eq!(fake.served(), 0);

        fake.refuse_calls(None);
        let items = call_items(&*serving, request(FAKE_MODEL), mock_context()).await;
        assert_eq!(finish_reason(&items), Some(FinishReason::Stop));
        assert_eq!(fake.served(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_call_does_not_return() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.stall_calls(true);

        let call = token_call(&*serving, request(FAKE_MODEL), mock_context());
        assert!(
            tokio::time::timeout(Duration::from_secs(3600), call)
                .await
                .is_err()
        );
        assert_eq!(fake.served(), 0);

        fake.stall_calls(false);
        let call = token_call(&*serving, request(FAKE_MODEL), mock_context());
        assert!(call.await.is_ok());
    }

    #[tokio::test]
    async fn a_held_call_gives_no_item_until_the_release() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.hold_calls();

        let request = request_with_max_tokens(FAKE_MODEL, Some(2));
        let mut call = token_call(&*serving, request, mock_context())
            .await
            .unwrap();
        assert_eq!(fake.held(), 1);
        assert_eq!(fake.served(), 0, "a held call is not a served call");
        assert!(call.stream.next().now_or_never().is_none());

        fake.release_calls();
        let items: Vec<_> = call.stream.collect().await;
        assert_eq!(token_ids(&items), [1, 2]);
        assert_eq!(finish_reason(&items), Some(FinishReason::Stop));
        assert_eq!(fake.held(), 0);

        // The release is for the later calls too.
        let later = request_with_max_tokens(FAKE_MODEL, None);
        call_items(&*serving, later, mock_context()).await;
        assert_eq!((fake.held(), fake.served()), (0, 1));
    }

    #[tokio::test]
    async fn a_held_call_that_is_cancelled_ends_with_a_cancelled_chunk() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.hold_calls();
        let context = mock_context();

        let call = token_call(&*serving, request(FAKE_MODEL), context.clone())
            .await
            .unwrap();
        context.stop_generating();
        let items: Vec<_> = call.stream.collect().await;

        assert_eq!(items.len(), 1);
        assert_eq!(finish_reason(&items), Some(FinishReason::Cancelled));
        assert_eq!(fake.held(), 0);
    }

    #[tokio::test]
    async fn a_held_call_that_the_host_drops_is_not_on_hold() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.hold_calls();

        let call = token_call(&*serving, request(FAKE_MODEL), mock_context())
            .await
            .unwrap();
        assert_eq!(fake.held(), 1);
        drop(call);

        assert_eq!(fake.held(), 0);
    }

    #[tokio::test]
    async fn a_cancelled_call_ends_with_a_cancelled_chunk_unless_the_fake_ignores_the_cancel() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        let cancelled_call = || async {
            let context = mock_context();
            let request = request_with_max_tokens(FAKE_MODEL, Some(5));
            let call = token_call(&*serving, request, context.clone())
                .await
                .unwrap();
            context.stop_generating();
            call.stream.collect::<Vec<_>>().await
        };

        let items = cancelled_call().await;
        assert!(token_ids(&items).is_empty());
        assert_eq!(finish_reason(&items), Some(FinishReason::Cancelled));

        fake.ignore_cancel(true);
        let items = cancelled_call().await;
        assert_eq!(token_ids(&items), [1, 2, 3, 4, 5]);
        assert_eq!(finish_reason(&items), Some(FinishReason::Stop));
    }

    #[tokio::test]
    async fn the_fake_counts_each_abort_that_the_host_runs() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;

        let call = token_call(&*serving, request(FAKE_MODEL), mock_context())
            .await
            .unwrap();
        assert_eq!(fake.aborts(), 0);

        call.abort().await;
        assert_eq!(fake.aborts(), 1);
    }

    #[tokio::test]
    async fn the_fake_keeps_the_largest_count_of_cached_tokens() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        let call_with_cached = |cached: usize| {
            let mut request = request(FAKE_MODEL);
            request.ensure_tracker().record_isl(3, Some(cached));
            call_items(&*serving, request, mock_context())
        };

        call_items(&*serving, request(FAKE_MODEL), mock_context()).await;
        assert_eq!(fake.largest_cached_tokens(), 0);

        call_with_cached(2).await;
        call_with_cached(1).await;
        assert_eq!(fake.largest_cached_tokens(), 2);
    }

    #[tokio::test]
    async fn connect_goes_to_the_fake_of_the_address() {
        let (first, second) = (FakePlugin::new(), FakePlugin::new());
        let plugin = fake_plugin_by_address([
            ("http://first:1", first.clone()),
            ("http://second:1", second.clone()),
        ]);
        assert_eq!(plugin.hosts(), [HostKind::Direct, HostKind::Sidecar]);
        let target =
            |address: &str| EngineTarget::new(address, HostKind::Direct, WorkerConfig::default());

        let connection = plugin.connect(&target("http://second:1")).await.unwrap();
        assert_eq!(connection.entries().len(), 1);
        assert_eq!((first.connects(), second.connects()), (0, 1));

        let error = plugin
            .connect(&target("http://third:1"))
            .await
            .err()
            .expect("the address has no fake");
        assert!(is_configuration_error(&error));
        assert_eq!(error.message(), "no fake engine at 'http://third:1'");
    }

    // --- One token call with no host ---

    /// What a serving object got for one call.
    #[derive(Debug, PartialEq)]
    struct SeenCall {
        probe: bool,
        /// The number of token IDs in the head.
        head_token_ids: usize,
        /// The token IDs of each item in.
        input: Vec<Vec<u32>>,
    }

    /// A serving object that records each call and gives an empty stream. It sets no abort.
    #[derive(Default)]
    struct RecordingServing {
        calls: parking_lot::Mutex<Vec<SeenCall>>,
    }

    #[async_trait]
    impl Serving<Tokens> for RecordingServing {
        async fn call(
            &self,
            head: TokenHead,
            input: ItemStream<TokenInput>,
            ctx: CallContext,
        ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
            let input: Vec<Vec<u32>> = input.map(|item| item.token_ids.to_vec()).collect().await;
            self.calls.lock().push(SeenCall {
                probe: ctx.is_probe(),
                head_token_ids: head.request().token_ids.len(),
                input,
            });
            Ok(((), futures::stream::empty().boxed()))
        }
    }

    #[tokio::test]
    async fn a_token_call_gives_the_head_and_one_item_in() {
        let serving = RecordingServing::default();

        let call = token_call(&serving, request(FAKE_MODEL), mock_context())
            .await
            .unwrap();

        assert_eq!(
            *serving.calls.lock(),
            [SeenCall {
                probe: false,
                head_token_ids: 0,
                input: vec![vec![1, 2, 3]],
            }]
        );
        assert_eq!(call.stream.count().await, 0);
    }

    #[tokio::test]
    async fn a_token_call_copies_the_probe_mark_of_the_request_into_the_context() {
        let serving = RecordingServing::default();
        let mut probe = request(FAKE_MODEL);
        probe.is_probe = true;

        token_call(&serving, probe, mock_context()).await.unwrap();

        assert!(serving.calls.lock()[0].probe);
    }

    #[tokio::test]
    async fn the_abort_of_a_call_does_nothing_when_the_plugin_set_none() {
        let serving = RecordingServing::default();
        let call = token_call(&serving, request(FAKE_MODEL), mock_context())
            .await
            .unwrap();

        call.abort().await;
    }

    #[tokio::test]
    async fn a_token_call_with_a_context_of_the_test_keeps_that_context() {
        let serving = RecordingServing::default();
        let ctx = CallContext::new(mock_context(), None).with_probe(true);

        // The request has no probe mark: the mark comes from the context of the test.
        token_call_with_context(&serving, request(FAKE_MODEL), ctx)
            .await
            .unwrap();

        assert!(serving.calls.lock()[0].probe);
    }

    #[tokio::test]
    #[should_panic(expected = "the entry has the frames payload, not tokens")]
    async fn tokens_serving_panics_for_an_entry_with_a_different_payload() {
        let fake = FakePlugin::new().with_entries([FakeEntry::frames()]);
        let entries = fake_connection(&fake).await.entries();
        tokens_serving(&entries[0]);
    }

    // --- The conformance suite of a plugin ---

    async fn conformance(fake: &FakePlugin) -> Result<(), ConformanceFailure> {
        let target = fake_target(HostKind::Sidecar);
        run_plugin_conformance(fake, &target, ConformanceMode::Token).await
    }

    #[tokio::test]
    async fn the_fake_plugin_satisfies_conformance_on_each_host() {
        for host in [HostKind::Direct, HostKind::Sidecar] {
            let fake = FakePlugin::new().with_entries([FakeEntry::tokens()
                .with_zmq_kv_events("tcp://127.0.0.1:5557", 0)
                .with_zmq_kv_events("tcp://127.0.0.1:5558", 1)]);

            run_plugin_conformance(&fake, &fake_target(host), ConformanceMode::Token)
                .await
                .expect("conformance");

            assert_eq!(fake.connects(), 2, "the suite connects two times");
            assert_eq!(fake.closes(), 4, "two closes for each connection");
            assert_eq!(fake.served(), 10, "one call, eight calls, one cancelled");
            assert_eq!(
                fake.aborts(),
                1,
                "the suite runs the abort of the cancelled call"
            );
            assert_eq!(fake.last_target().unwrap().host, host);
        }
    }

    #[tokio::test]
    async fn the_fake_plugin_satisfies_conformance_in_encode_mode() {
        let fake = FakePlugin::new();
        fake.script_stream([Ok(encode_result_chunk())]);
        let mut target = fake_target(HostKind::Sidecar);
        target.worker.disaggregation_mode = crate::disagg::DisaggregationMode::Encode;

        run_plugin_conformance(&fake, &target, ConformanceMode::Encode)
            .await
            .expect("encode conformance");

        assert_eq!(fake.served(), 10);
    }

    #[tokio::test]
    async fn conformance_fails_on_a_plugin_that_cannot_connect() {
        let fake = FakePlugin::new();
        fake.set_up(false);

        let result = conformance(&fake).await;

        assert!(
            matches!(&result, Err(ConnectFailed(m)) if m.contains("the fake engine is down")),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn conformance_fails_on_a_plugin_that_a_host_rejects() {
        let no_sidecar = FakePlugin::new().with_hosts([HostKind::Direct]);
        let result = conformance(&no_sidecar).await;
        assert!(
            matches!(
                &result,
                Err(ConnectionRejected(reason))
                    if reason == "the plugin does not support the sidecar host"
            ),
            "{result:?}"
        );
        assert_eq!(no_sidecar.connects(), 0, "no connect to a refused plugin");

        let no_entries = FakePlugin::new().with_entries([]);
        let result = conformance(&no_entries).await;
        assert!(
            matches!(&result, Err(ConnectionRejected(reason)) if reason == NO_ENTRIES),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn conformance_fails_on_an_empty_model_id() {
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens().describe(|description| {
            description.model.clear();
            description.served_model_name = Some("served-model".to_string());
        })]);

        let result = conformance(&fake).await;

        assert!(matches!(result, Err(EmptyModel)), "{result:?}");
    }

    #[tokio::test]
    async fn conformance_fails_on_two_kv_event_sources_with_one_rank() {
        let fake = FakePlugin::new().with_entries([FakeEntry::tokens()
            .with_zmq_kv_events("tcp://127.0.0.1:5557", 0)
            .with_zmq_kv_events("tcp://127.0.0.1:5558", 0)]);

        let result = conformance(&fake).await;

        assert!(matches!(result, Err(KvEventRanksNotUnique)), "{result:?}");
    }

    #[tokio::test]
    async fn conformance_fails_on_ranks_that_change_at_the_second_connect() {
        let entry =
            |dp_rank| FakeEntry::tokens().with_zmq_kv_events("tcp://127.0.0.1:5557", dp_rank);
        let fake = FakePlugin::new().with_entries([entry(0)]);
        let controls = fake.clone();
        fake.at_close(move || controls.set_entries([entry(1)]));

        let result = conformance(&fake).await;

        assert!(matches!(result, Err(KvEventRanksChanged)), "{result:?}");
        // The hook holds a clone of the fake: take it out.
        fake.at_close(|| {});
    }

    #[tokio::test]
    async fn conformance_fails_on_a_call_that_the_plugin_refuses() {
        let fake = FakePlugin::new();
        fake.refuse_calls(Some(worker_unavailable("the engine is full")));

        let result = conformance(&fake).await;

        assert!(
            matches!(&result, Err(CallFailed(m)) if m.contains("the engine is full")),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn conformance_fails_on_a_stream_that_is_not_well_formed() {
        let broken = |items: Vec<Result<LLMEngineOutput, DynamoError>>| async move {
            let fake = FakePlugin::new();
            fake.script_stream(items);
            conformance(&fake).await
        };

        let result = broken(vec![]).await;
        assert!(matches!(result, Err(NoChunksYielded)), "{result:?}");

        let result = broken(vec![Ok(chunk::token(1))]).await;
        assert!(matches!(result, Err(NoTerminalChunk)), "{result:?}");

        let result = broken(vec![Ok(LLMEngineOutput::stop()), Ok(chunk::token(1))]).await;
        assert!(matches!(result, Err(ChunkAfterTerminal)), "{result:?}");

        let result = broken(vec![Err(engine_shutdown("the engine stopped"))]).await;
        assert!(
            matches!(&result, Err(StreamYieldedError(m)) if m.contains("the engine stopped")),
            "{result:?}"
        );

        let wrong_usage = LLMEngineOutput::stop().with_usage(usage(3, 5));
        let result = broken(vec![Ok(chunk::token(1)), Ok(wrong_usage)]).await;
        assert!(
            matches!(
                result,
                Err(CompletionTokensMismatch {
                    chunked: 1,
                    reported: 5
                })
            ),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn conformance_fails_on_calls_at_the_same_time_that_give_no_item() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        fake.script_stream([]);

        let result = check_concurrent_calls(&*serving, FAKE_MODEL, ConformanceMode::Token).await;
        assert!(
            matches!(&result, Err(ConcurrentCallFailed(m)) if m == "stream was empty"),
            "{result:?}"
        );

        fake.refuse_calls(Some(worker_unavailable("the engine is full")));
        let result = check_concurrent_calls(&*serving, FAKE_MODEL, ConformanceMode::Token).await;
        assert!(
            matches!(&result, Err(ConcurrentCallFailed(m)) if m.contains("the engine is full")),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn conformance_fails_on_a_plugin_that_ignores_the_cancel() {
        let fake = FakePlugin::new();
        fake.ignore_cancel(true);

        let result = conformance(&fake).await;

        assert!(matches!(result, Err(CancellationIgnored)), "{result:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn conformance_fails_on_a_cancelled_call_that_does_not_end() {
        let fake = FakePlugin::new();
        let serving = fake_serving(&fake).await;
        // The stream of a held call that does not read the cancel never gives an item.
        fake.hold_calls();
        fake.ignore_cancel(true);
        let deadline = Duration::from_secs(2);

        let result =
            check_call_cancellation(&*serving, FAKE_MODEL, ConformanceMode::Token, deadline).await;

        assert!(
            matches!(result, Err(CancellationNotObserved { after }) if after == deadline),
            "{result:?}"
        );
        assert_eq!(fake.aborts(), 1, "the suite ran the abort of the call");
    }

    #[tokio::test]
    async fn conformance_fails_on_a_connection_that_is_lost_while_it_serves() {
        let fake = FakePlugin::new();
        fake.lose_new_connections(Some(engine_shutdown("the engine stopped")));

        let result = conformance(&fake).await;

        assert!(
            matches!(&result, Err(LostWhileServing(m)) if m.contains("the engine stopped")),
            "{result:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn conformance_fails_on_a_close_that_does_not_end() {
        let fake = FakePlugin::new();
        fake.hang_close();

        let result = conformance(&fake).await;

        assert!(
            matches!(
                result,
                Err(CloseNotEnded {
                    call: "close",
                    after: CLOSE_LIMIT
                })
            ),
            "{result:?}"
        );
        assert_eq!(fake.closes(), 1);
    }

    #[tokio::test]
    async fn encode_conformance_fails_on_a_stream_that_is_not_one_encoder_result() {
        let encode = |fake: FakePlugin| async move {
            let target = fake_target(HostKind::Sidecar);
            run_plugin_conformance(&fake, &target, ConformanceMode::Encode).await
        };

        // A token stream: the eight token chunks that the request asks for, and a `Stop` chunk.
        let result = encode(FakePlugin::new()).await;
        assert!(
            matches!(result, Err(EncodeChunkCount { count: 9 })),
            "{result:?}"
        );

        let no_result = FakePlugin::new();
        no_result.script_stream([Ok(LLMEngineOutput::stop())]);
        let result = encode(no_result).await;
        assert!(
            matches!(result, Err(EncoderResultExpectedObject)),
            "{result:?}"
        );
    }

    #[test]
    fn a_failure_of_the_plugin_suite_says_what_failed() {
        assert_eq!(
            ConnectFailed("down".to_string()).to_string(),
            "connect() failed: down"
        );
        assert_eq!(
            ConnectionRejected(NO_ENTRIES.to_string()).to_string(),
            "a host rejects the connection: a connection with no entries is not built on this branch"
        );
        assert_eq!(
            EmptyModel.to_string(),
            "Description.model of the tokens entry is empty"
        );
        assert_eq!(
            CallFailed("full".to_string()).to_string(),
            "call() failed: full"
        );
        assert_eq!(
            ConcurrentCallFailed("full".to_string()).to_string(),
            "concurrent call()s failed: full"
        );
        assert_eq!(
            LostWhileServing("stopped".to_string()).to_string(),
            "lost() resolved while the connection served: stopped"
        );
        let close = CloseNotEnded {
            call: "the second close",
            after: CLOSE_LIMIT,
        };
        assert_eq!(close.to_string(), "the second close did not end within 10s");
        assert!(
            KvEventRanksNotUnique
                .to_string()
                .contains("the same dp_rank")
        );
        assert!(
            KvEventRanksChanged
                .to_string()
                .contains("different dp_ranks")
        );
    }
}
