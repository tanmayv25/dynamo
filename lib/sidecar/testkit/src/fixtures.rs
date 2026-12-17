// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What an in-process suite needs to drive an engine plugin as a host does: a connection with
//! its one tokens entry, and the requests and calls of the suite.

use std::sync::Arc;

use dynamo_backend_common::connection::{
    AbortSlot, CallContext, Description, EngineConnection, EnginePlugin, EngineTarget,
    KvEventSource, ReplyStream, Serving, Tokens,
};
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::testing::{token_call_with_context, tokens_serving};
use dynamo_backend_common::{
    AsyncEngineContext, DynamoError, LLMEngineOutput, PreprocessedRequest, StopConditions,
};
use futures::StreamExt;

pub type Outputs = Vec<Result<LLMEngineOutput, DynamoError>>;

pub fn request(model: &str, tokens: Vec<u32>, max_tokens: u32) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model(model.to_owned())
        .token_ids(tokens)
        .sampling_options(Default::default())
        .output_options(Default::default())
        .stop_conditions(StopConditions {
            max_tokens: Some(max_tokens),
            ..Default::default()
        })
        .build()
        .unwrap()
}

/// A connection of an engine plugin and its one tokens entry, taken as a host takes them.
pub struct Connected {
    connection: Box<dyn EngineConnection>,
    /// What the entry serves.
    pub description: Description,
    /// The KV event sources of the entry.
    pub kv_events: Vec<KvEventSource>,
    serving: Arc<dyn Serving<Tokens>>,
}

impl Connected {
    /// Check the parameters of `target` and call `connect` of `plugin`, as a host does, and
    /// take the one entry of the connection. Parameters that the plugin refuses give an error
    /// with the class invalid argument and no `connect`. It panics if the connection does not
    /// have exactly one tokens entry.
    pub async fn connect(
        plugin: &dyn EnginePlugin,
        target: &EngineTarget,
    ) -> Result<Self, DynamoError> {
        plugin
            .validate(&target.parameters)
            .map_err(|error| invalid_argument(format!("engine parameters: {error}")))?;
        let connection = plugin.connect(target).await?;
        let mut entries = connection.entries();
        assert_eq!(entries.len(), 1, "the connection must have one entry");
        let entry = entries.remove(0);
        let serving = tokens_serving(&entry);
        Ok(Self {
            connection,
            description: entry.description,
            kv_events: entry.kv_events,
            serving,
        })
    }

    /// The serving object of the entry.
    pub fn serving(&self) -> &dyn Serving<Tokens> {
        self.serving.as_ref()
    }

    /// Make one token call. It gives the stream out and the abort slot of the call, which a
    /// host runs after a cancel.
    pub async fn call(
        &self,
        request: PreprocessedRequest,
        context: Arc<dyn AsyncEngineContext>,
    ) -> Result<(ReplyStream<LLMEngineOutput>, AbortSlot), DynamoError> {
        let ctx = CallContext::new(context, None).with_probe(request.is_probe);
        self.call_with_context(request, ctx).await
    }

    /// [`call`](Self::call) with a context that the test made, for example one with a
    /// first-token sender.
    pub async fn call_with_context(
        &self,
        request: PreprocessedRequest,
        ctx: CallContext,
    ) -> Result<(ReplyStream<LLMEngineOutput>, AbortSlot), DynamoError> {
        // The call can fail before it gives a stream, and the slot is still the one of the call.
        let abort = ctx.abort_slot();
        let call = token_call_with_context(self.serving(), request, ctx).await?;
        Ok((call.stream, abort))
    }

    /// Make one token call and give its stream out.
    pub async fn generate(
        &self,
        request: PreprocessedRequest,
        context: Arc<dyn AsyncEngineContext>,
    ) -> Result<ReplyStream<LLMEngineOutput>, DynamoError> {
        self.call(request, context).await.map(|(stream, _)| stream)
    }

    /// Resolves when the plugin reports the engine lost.
    pub async fn lost(&self) -> DynamoError {
        self.connection.lost().await
    }

    /// Close the connection. A second call does nothing.
    pub async fn close(&self) {
        self.connection.close().await;
    }
}

pub async fn collect(
    engine: &Connected,
    request: PreprocessedRequest,
    context: Arc<dyn AsyncEngineContext>,
) -> Outputs {
    crate::bounded("collect generation", async {
        match engine.generate(request, context).await {
            Ok(stream) => stream.collect().await,
            Err(error) => vec![Err(error)],
        }
    })
    .await
}
