// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The request and the output of a token call, and helpers that build an output chunk.
//!
//! A serving object of the tokens payload ([`Serving`](crate::connection::Serving) of
//! [`Tokens`](crate::connection::Tokens)) gets a [`PreprocessedRequest`] and gives a stream of
//! [`LLMEngineOutput`] chunks. These are the types that preprocessing, routing and the frontend
//! use, so a plugin has no translation layer. The module re-exports them, with the types of
//! the fields that a plugin names, so that a plugin crate imports them from this crate.

pub use crate::first_token::FirstTokenNotifier;
pub use dynamo_frontend_protocols::worker::llm_backend::{LLMEngineOutput, TopLogprob};
pub use dynamo_frontend_protocols::worker::preprocessor::{
    BootstrapInfo, KvHint, KvHintAction, MultimodalData, PrefillResult, PreprocessedRequest,
    RoutingHints,
};
pub use dynamo_frontend_protocols::worker::{
    FinishReason, GuidedDecodingOptions, OutputOptions, SamplingOptions, StopConditions,
};
pub use dynamo_protocols::types::{CompletionUsage, PromptTokensDetails, StopReason};
pub use dynamo_runtime::engine::AsyncEngineContext;

/// Non-terminal chunk constructor. Terminal chunks come from upstream
/// [`LLMEngineOutput::cancelled`] / `::stop` / `::length` / `::error`.
pub mod chunk {
    use super::LLMEngineOutput;

    /// Non-terminal chunk carrying a single token.
    pub fn token(id: u32) -> LLMEngineOutput {
        LLMEngineOutput {
            token_ids: vec![id],
            ..Default::default()
        }
    }
}

/// Fluent setters for [`LLMEngineOutput`] — combine with upstream
/// constructors (`LLMEngineOutput::length()`, `::cancelled()`, etc.) to
/// avoid the `let mut output = ...; output.field = ...;` pattern.
///
/// ```ignore
/// use dynamo_backend_common::{LLMEngineOutput, LLMEngineOutputExt, usage};
///
/// yield LLMEngineOutput::length()
///     .with_tokens(vec![final_id])
///     .with_usage(usage(prompt_len, n));
/// ```
pub trait LLMEngineOutputExt: Sized {
    /// Replace `token_ids`.
    fn with_tokens(self, tokens: Vec<u32>) -> Self;
    /// Attach usage stats.
    fn with_usage(self, usage: CompletionUsage) -> Self;
    /// Attach an `encoder_result` handoff payload.
    ///
    /// Signature takes `serde_json::Map<String, serde_json::Value>` (not
    /// bare `Value`) so the object-only Wire Shape invariant is
    /// type-enforced and the setter stays infallible -- there is no way
    /// to pass an array or scalar through this API. The setter wraps the
    /// `Map` in `Value::Object(...)` internally.
    fn with_encoder_result(
        self,
        encoder_result: serde_json::Map<String, serde_json::Value>,
    ) -> Self;
}

impl LLMEngineOutputExt for LLMEngineOutput {
    fn with_tokens(mut self, tokens: Vec<u32>) -> Self {
        self.token_ids = tokens;
        self
    }
    fn with_usage(mut self, usage: CompletionUsage) -> Self {
        self.completion_usage = Some(usage);
        self
    }
    fn with_encoder_result(
        mut self,
        encoder_result: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        self.encoder_result = Some(Box::new(serde_json::Value::Object(encoder_result)));
        self
    }
}

/// Build a [`CompletionUsage`] from prompt and completion counts.
/// `total_tokens` saturates on overflow (realistic LLM contexts are far
/// from `u32::MAX`).
pub fn usage(prompt_tokens: u32, completion_tokens: u32) -> CompletionUsage {
    CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: None,
        completion_tokens_details: None,
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::watch;

    use super::*;

    #[test]
    fn first_token_notifier_is_one_shot() {
        let (tx, mut rx) = watch::channel(false);
        let notifier =
            FirstTokenNotifier::for_request(Some(tx), None, "", None).expect("abort action exists");

        notifier.notify();
        assert!(rx.has_changed().unwrap());
        assert!(*rx.borrow_and_update());

        notifier.notify();
        assert!(!rx.has_changed().unwrap());
    }

    #[test]
    fn chunk_token_sets_only_token_ids() {
        let c = chunk::token(42);
        assert_eq!(c.token_ids, vec![42]);
        assert!(c.finish_reason.is_none());
        assert!(c.completion_usage.is_none());
    }

    #[test]
    fn ext_with_tokens_and_with_usage() {
        let terminal = LLMEngineOutput::length()
            .with_tokens(vec![1, 2, 3])
            .with_usage(usage(10, 3));
        assert_eq!(terminal.token_ids, vec![1, 2, 3]);
        assert!(matches!(terminal.finish_reason, Some(FinishReason::Length)));
        assert_eq!(terminal.completion_usage.unwrap().total_tokens, 13);
    }

    #[test]
    fn usage_sums_totals() {
        let u = usage(7, 11);
        assert_eq!(u.total_tokens, 18);
    }

    #[test]
    fn usage_saturates_on_overflow() {
        let u = usage(u32::MAX, 10);
        assert_eq!(u.total_tokens, u32::MAX);
    }

    /// `with_encoder_result` takes `Map<String, Value>` (object-only by
    /// type) and stores it as `Value::Object(_)` so the Wire Shape
    /// invariant holds end-to-end. Round-trip: input Map -> stored
    /// Value::Object -> as_object() returns the same Map.
    #[test]
    fn ext_with_encoder_result_round_trips_map() {
        let mut input = serde_json::Map::new();
        input.insert(
            "embedding_handle".into(),
            serde_json::json!({"uri": "nixl://encoder/0", "shape": [1, 1024]}),
        );
        input.insert("aux".into(), serde_json::Value::String("extra".into()));

        let chunk = LLMEngineOutput::stop().with_encoder_result(input.clone());
        let stored = chunk
            .encoder_result
            .as_ref()
            .expect("encoder_result must be set after with_encoder_result");
        assert!(stored.is_object(), "encoder_result must be Value::Object");
        assert_eq!(stored.as_object().unwrap(), &input);
    }
}
