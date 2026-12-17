// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine connection interface, and the two hosts that serve an engine through it.
//!
//! An engine plugin connects Dynamo to an inference engine. Its crate implements the units of
//! [`connection`]: [`EnginePlugin`] (one object for each engine type), [`EngineConnection`]
//! (one connection to one engine) and [`Serving`] (the call of one entry). The crate root
//! re-exports the interface, so a plugin crate imports its names from
//! `dynamo_backend_common` or from `dynamo_backend_common::connection`.
//!
//! A host calls the plugin. This crate has the two hosts:
//!
//! - The sidecar host: a [`Worker`] serves one entry of a connection, in a worker process
//!   beside the engine. The runner of `dynamo-sidecar-common` makes the connection and gives
//!   its entry to the `Worker`; the `main.rs` of each sidecar calls that runner.
//! - The direct host ([`direct`]): the frontend dials each engine itself and serves the
//!   entry in its own process.
//!
//! [`host`] has what the two hosts share: the time limits, the accept checks of a connection
//! and the capability report. [`plugins`] is the registry of the engine types that are
//! linked into an image. The module `testing`, behind the cargo feature of the same name, has
//! the conformance suite of a plugin and a fake plugin for the tests of a host.
//!
//! A token call takes a [`PreprocessedRequest`] and gives [`LLMEngineOutput`] chunks: the
//! same types that the rest of the Rust pipeline uses.
//!
//! The crate also owns the services that run in a worker next to its engine:
//! [`admission_gate`] (one admission gate per backend worker, in front of the engine),
//! [`first_token`] (the first-token notification), and [`kv_publisher`] (the KV event and
//! worker metrics publishers, the ZMQ listener and its recovery).
//! It never depends on `dynamo-llm`, `dynamo-mocker`, or `dynamo-telemetry`;
//! `dynamo-llm` depends on this crate.
//!
//! `lib/backends/DESIGN.md` has the rules of the interface.

mod adapter;
pub mod admission_gate;
pub mod args;
pub mod connection;
pub mod direct;
pub mod disagg;
pub mod engine;
pub mod error;
pub mod first_token;
pub mod host;
pub mod kv_publisher;
mod metrics;
pub mod plugins;
mod publisher;
mod rl;
pub mod structural_tag;
pub mod telemetry;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod topology;
pub mod transport;
#[cfg(debug_assertions)]
mod validate;
pub mod worker;

// Only the tracing guard of the shared test helpers is used here.
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../runtime/src/test_utils.rs"]
mod test_utils;
pub use args::CommonArgs;
// The connection interface, name by name: a second root item with one of these names does
// not compile.
pub use connection::{
    AbortSlot, CallContext, Canary, ComponentSnapshot, ControlHandler, ControlInfo, ControlKind,
    Controls, DEFAULT_CONNECT_TIMEOUT, Description, EngineConnection, EngineParameters,
    EngineParametersError, EnginePlugin, EngineTarget, Entry, EntryList, EntryServing, Frame,
    FrameHead, FrameKind, FrameReplyHead, Frames, FramesDescription, HEALTH_CHECK_KEY, HostKind,
    ItemStream, Json, JsonHead, KvEventSource, LoadSource, LoadStream, LoraAdapter, MetricsText,
    OnPublisherReady, Operation, Payload, PayloadKind, ReleaseRule, ReplyStream, Serving, Shapes,
    StreamShape, TokenDescription, TokenHead, TokenInput, Tokens,
};
pub use disagg::DisaggregationMode;
pub use dynamo_model_card::model_type::ModelInput;
pub use engine::{
    AsyncEngineContext, BootstrapInfo, CompletionUsage, FinishReason, FirstTokenNotifier,
    GuidedDecodingOptions, KvHint, KvHintAction, LLMEngineOutput, LLMEngineOutputExt,
    MultimodalData, OutputOptions, PrefillResult, PreprocessedRequest, PromptTokensDetails,
    SamplingOptions, StopConditions, StopReason, TopLogprob, chunk, usage,
};
pub use error::{BackendError, DynamoError, ErrorType};
pub use kv_publisher::KvEventPublisher;
pub use rl::{RlAdminBaseUrl, RlWorkerMetadata};
pub use worker::{RuntimeConfig, Worker, WorkerConfig};
