// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The three payloads of a call: tokens, frames and JSON values.

use std::sync::Arc;

use bytes::Bytes;
use dynamo_frontend_protocols::TokenIdType;
use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::{
    MultimodalDataMap, MultimodalItemRef, MultimodalUuidMap, PreprocessedRequest,
};
use futures::StreamExt;

use super::serving::{ItemStream, Payload};
use crate::error::{DynamoError, invalid_argument};

/// The tokens payload: typed items that Dynamo reads.
///
/// - Head in: a [`TokenHead`], the values that are fixed for the call.
/// - One item in: a [`TokenInput`], the token IDs with their media references. The router
///   selects the replica from the token IDs of the first item in.
/// - Head out: none.
/// - One item out: a token chunk with token IDs, a finish reason and the usage.
///
/// The last item out is a chunk with a finish reason, or an error. No item follows it. After a
/// cancel the last chunk has the finish reason cancelled.
///
/// An entry with the role encode has this payload: the item in has the media, and the one item
/// out has the encoder result.
#[derive(Clone, Copy, Debug)]
pub struct Tokens;

impl Payload for Tokens {
    type Head = TokenHead;
    type In = TokenInput;
    type ReplyHead = ();
    type Out = LLMEngineOutput;
}

/// The frames payload: HTTP or WebSocket frames that Dynamo forwards.
///
/// The relay and the router read the head, the reply head and a close frame. They do not read a
/// body. The HTTP service reads a body only for a model rule that names a field of the body,
/// and a typed handler reads it for chat and completions.
///
/// For an HTTP exchange the frames of one direction are the body, in order, and the frame
/// borders have no meaning. For a WebSocket each frame is one message.
#[derive(Clone, Copy, Debug)]
pub struct Frames;

impl Payload for Frames {
    type Head = FrameHead;
    type In = Frame;
    type ReplyHead = FrameReplyHead;
    type Out = Frame;
}

/// The JSON payload: JSON values that a typed endpoint of the frontend reads, for example for a
/// tensor model. The router does not read them.
#[derive(Clone, Copy, Debug)]
pub struct Json;

impl Payload for Json {
    type Head = JsonHead;
    type In = serde_json::Value;
    type ReplyHead = ();
    type Out = serde_json::Value;
}

/// The head of a token call: the values that are fixed for the call. They are the model, the
/// sampling values, the stop rules, the output options and the routing hints.
///
/// It holds the request of the pipeline with no token IDs and no media. The host makes it with
/// [`split`](Self::split). A plugin reads it with [`request`](Self::request), or joins it with
/// the first item in to get the whole request back ([`join_first`](Self::join_first)).
///
/// `Debug` prints what the request of the pipeline prints: the model and the output options,
/// and no extra argument of the client.
#[derive(Clone, Debug)]
pub struct TokenHead {
    request: PreprocessedRequest,
}

impl TokenHead {
    /// Split a request into the head and the first item in. The token IDs and the media move
    /// into the item; nothing is copied.
    ///
    /// The host calls it one time for each call, after it read the release rule of the entry
    /// on the whole request. A plugin calls it to make the head and the item of a
    /// [`Canary`](super::Canary).
    pub fn split(mut request: PreprocessedRequest) -> (TokenHead, TokenInput) {
        let release = request.is_encoder_result_release();
        let input = TokenInput {
            token_ids: std::mem::take(&mut request.token_ids),
            prompt_embeds: request.prompt_embeds.take(),
            multi_modal_data: request.multi_modal_data.take(),
            multi_modal_uuids: request.multi_modal_uuids.take(),
            multi_modal_order: request.multi_modal_order.take(),
            release,
        };
        (TokenHead { request }, input)
    }

    /// Take the first item of the stream in and join it with the head: the whole request of
    /// a call with one item in. A plugin calls it at the start of
    /// [`call`](super::Serving::call). A stream in with no item gives an error with the class
    /// invalid argument.
    pub async fn join_first(
        self,
        input: &mut ItemStream<TokenInput>,
    ) -> Result<PreprocessedRequest, DynamoError> {
        let first = input
            .next()
            .await
            .ok_or_else(|| invalid_argument("a token call needs one item in"))?;
        Ok(self.into_request(first))
    }

    /// Join the head and one item in. The result is equal to the request that
    /// [`split`](Self::split) got. The token IDs and the media move back; nothing is copied.
    pub fn into_request(self, input: TokenInput) -> PreprocessedRequest {
        // All fields, so that a new field of the item does not compile until it is joined.
        let TokenInput {
            token_ids,
            prompt_embeds,
            multi_modal_data,
            multi_modal_uuids,
            multi_modal_order,
            release: _,
        } = input;
        let mut request = self.request;
        request.token_ids = token_ids;
        request.prompt_embeds = prompt_embeds;
        request.multi_modal_data = multi_modal_data;
        request.multi_modal_uuids = multi_modal_uuids;
        request.multi_modal_order = multi_modal_order;
        request
    }

    /// The fixed values of the call. Its token IDs are empty and its media fields are `None`:
    /// they are in the items in.
    pub fn request(&self) -> &PreprocessedRequest {
        &self.request
    }
}

/// One item in of a token call: the token IDs with their media references.
///
/// `Debug` prints the sizes of the item and not its content: the token IDs, the embeddings and
/// the media are data of the client.
#[derive(Clone, Default)]
pub struct TokenInput {
    /// The token IDs of the prompt.
    pub token_ids: Arc<Vec<TokenIdType>>,
    /// Embeddings that take the place of the token IDs: a base64-encoded tensor.
    pub prompt_embeds: Option<String>,
    /// The media of the prompt, for each modality.
    pub multi_modal_data: Option<MultimodalDataMap>,
    /// The cache identities of the media, in the order of `multi_modal_data`.
    pub multi_modal_uuids: Option<MultimodalUuidMap>,
    /// The media references in the order of the content parts of the prompt.
    pub multi_modal_order: Option<Vec<MultimodalItemRef>>,
    /// The release mark: the item has no input for the model. It asks an entry with the role
    /// encode to release the encoder result that the head names. [`TokenHead::split`] sets it.
    /// It is a copy of what the head has, and [`TokenHead::into_request`] does not read it.
    pub release: bool,
}

impl std::fmt::Debug for TokenInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let media_count: usize = self
            .multi_modal_data
            .iter()
            .flat_map(|media| media.values())
            .map(Vec::len)
            .sum();
        formatter
            .debug_struct("TokenInput")
            .field("token_count", &self.token_ids.len())
            .field("has_prompt_embeds", &self.prompt_embeds.is_some())
            .field("media_count", &media_count)
            .field("release", &self.release)
            .finish_non_exhaustive()
    }
}

/// The names of the headers of a frame call. `Debug` prints them with no value, because the
/// value of a header can be a secret.
fn header_names(headers: &[(String, String)]) -> Vec<&str> {
    headers.iter().map(|(name, _)| name.as_str()).collect()
}

/// The head of a frame call: the request line and the headers that the frontend forwards.
///
/// `Debug` prints the names of the headers and not their values, and not the query: each can
/// have a secret of the client.
#[derive(Clone, PartialEq, Eq)]
pub struct FrameHead {
    /// The HTTP verb, for example `POST`.
    pub verb: String,
    /// The path of the operation.
    pub path: String,
    /// The query string, with no `?`.
    pub query: Option<String>,
    /// The forwarded headers, as name and value.
    pub headers: Vec<(String, String)>,
    /// The model that the call names, if it names one.
    pub model: Option<String>,
}

impl std::fmt::Debug for FrameHead {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FrameHead")
            .field("verb", &self.verb)
            .field("path", &self.path)
            .field("has_query", &self.query.is_some())
            .field("header_names", &header_names(&self.headers))
            .field("model", &self.model)
            .finish()
    }
}

/// What one [`Frame`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    /// A text message. The data is UTF-8.
    Text,
    /// A binary message, or a part of an HTTP body.
    Binary,
    /// The sender closes the call. The frame can have a close code and a reason.
    Close,
}

/// One item of a frame call, in or out. The relay forwards it and does not read the data.
///
/// `Debug` prints the length of the data and not the data.
#[derive(Clone, PartialEq, Eq)]
pub struct Frame {
    /// Text, binary or close.
    pub kind: FrameKind,
    /// The data of the frame, also for a text frame.
    pub data: Bytes,
    /// The close code of a close frame. The code 1012 from the engine says that the engine
    /// starts again: the router passes over the replica for the inhibition time.
    pub code: Option<u16>,
    /// The reason of a close frame.
    pub reason: Option<String>,
}

impl std::fmt::Debug for Frame {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Frame")
            .field("kind", &self.kind)
            .field("data_len", &self.data.len())
            .field("code", &self.code)
            .field("reason", &self.reason)
            .finish()
    }
}

/// The reply head of a frame call. The host reads the status: 429 or 503 is an overload, each
/// other 5xx but 501 makes the router pass over the replica for the inhibition time.
///
/// `Debug` prints the names of the headers and not their values.
#[derive(Clone, PartialEq, Eq)]
pub struct FrameReplyHead {
    /// The HTTP status.
    pub status: u16,
    /// The headers of the reply, as name and value.
    pub headers: Vec<(String, String)>,
    /// The WebSocket subprotocol that the engine selected.
    pub subprotocol: Option<String>,
}

impl std::fmt::Debug for FrameReplyHead {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FrameReplyHead")
            .field("status", &self.status)
            .field("header_names", &header_names(&self.headers))
            .field("subprotocol", &self.subprotocol)
            .finish()
    }
}

/// The head of a JSON call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonHead {
    /// The model that the call names.
    pub model: String,
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use async_trait::async_trait;
    use dynamo_frontend_protocols::worker::preprocessor::{MultimodalData, RELEASE_ENCODER_RESULT};
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_runtime::engine::AsyncEngineContextProvider;
    use dynamo_runtime::pipeline::Context;
    use futures::stream::BoxStream;

    use super::*;
    use crate::connection::{CallContext, EntryServing, ReplyStream, Serving};

    fn request(token_ids: Vec<TokenIdType>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(token_ids)
            .stop_conditions(StopConditions {
                max_tokens: Some(8),
                ..Default::default()
            })
            .sampling_options(SamplingOptions {
                temperature: Some(0.5),
                ..Default::default()
            })
            .output_options(OutputOptions::default())
            .build()
            .expect("build request")
    }

    fn media_request() -> PreprocessedRequest {
        let mut request = request(vec![1, 2, 3]);
        request.prompt_embeds = Some("AAAA".to_string());
        request.multi_modal_data = Some(
            [(
                "image".to_string(),
                vec![MultimodalData::RawUrl(
                    "data:image/png;base64,AA==".to_string(),
                )],
            )]
            .into(),
        );
        request.multi_modal_uuids = Some([("image".to_string(), vec![Some("id-1".into())])].into());
        request.multi_modal_order = Some(vec![MultimodalItemRef {
            modality: "image".to_string(),
            index: 0,
        }]);
        request.extra_args = Some(serde_json::json!({ "key": "value" }));
        request.annotations = vec!["note".to_string()];
        request
    }

    #[test]
    fn a_token_request_splits_and_joins_with_no_change() {
        let request = media_request();
        let before = serde_json::to_value(&request).unwrap();
        let ids = request.token_ids.clone();

        let (head, input) = TokenHead::split(request);
        let joined = head.into_request(input);

        assert_eq!(serde_json::to_value(&joined).unwrap(), before);
        // The same storage: the token IDs moved, they were not copied.
        assert!(Arc::ptr_eq(&joined.token_ids, &ids));
    }

    #[test]
    fn the_head_of_a_token_call_has_no_token_ids_and_no_media() {
        let (head, input) = TokenHead::split(media_request());

        let fixed = head.request();
        assert!(fixed.token_ids.is_empty());
        assert!(fixed.prompt_embeds.is_none());
        assert!(fixed.multi_modal_data.is_none());
        assert!(fixed.multi_modal_uuids.is_none());
        assert!(fixed.multi_modal_order.is_none());
        assert_eq!(fixed.model, "model");
        assert_eq!(fixed.stop_conditions.max_tokens, Some(8));
        assert_eq!(fixed.sampling_options.temperature, Some(0.5));
        assert_eq!(fixed.annotations, vec!["note".to_string()]);

        assert_eq!(*input.token_ids, vec![1, 2, 3]);
        assert_eq!(input.prompt_embeds.as_deref(), Some("AAAA"));
        assert_eq!(input.multi_modal_data.unwrap()["image"].len(), 1);
        assert_eq!(
            input.multi_modal_uuids.unwrap()["image"],
            vec![Some("id-1".to_string())]
        );
        assert_eq!(input.multi_modal_order.unwrap().len(), 1);
    }

    #[test]
    fn a_release_request_marks_its_item_in() {
        let mut release = request(Vec::new());
        release.extra_args = Some(serde_json::json!({ RELEASE_ENCODER_RESULT: true }));
        release.encoder_result = Some(serde_json::json!({ "handle": "h-1" }));
        let before = serde_json::to_value(&release).unwrap();
        let (head, input) = TokenHead::split(release);
        assert!(input.release);
        // The head keeps the fields of the release, so the join gives the release back.
        assert_eq!(
            serde_json::to_value(head.into_request(input)).unwrap(),
            before
        );

        let (_, input) = TokenHead::split(request(vec![1, 2, 3]));
        assert!(!input.release);

        // The key with token IDs is not a release: a release has no input for the model.
        let mut with_input = request(vec![1]);
        with_input.extra_args = Some(serde_json::json!({ RELEASE_ENCODER_RESULT: true }));
        with_input.encoder_result = Some(serde_json::json!({ "handle": "h-1" }));
        let (_, input) = TokenHead::split(with_input);
        assert!(!input.release);
    }

    #[test]
    fn debug_of_a_token_call_prints_sizes_and_no_content() {
        let mut request = media_request();
        request.token_ids = Arc::new(vec![424_242, 434_343]);
        request.prompt_embeds = Some("EMBEDS-OF-THE-CLIENT".to_string());
        request.extra_args = Some(serde_json::json!({ "key": "ARGUMENT-OF-THE-CLIENT" }));
        let (head, input) = TokenHead::split(request);

        let item = format!("{input:?}");
        assert!(item.contains("token_count: 2"), "{item}");
        assert!(item.contains("has_prompt_embeds: true"), "{item}");
        assert!(item.contains("media_count: 1"), "{item}");
        assert!(item.contains("release: false"), "{item}");
        for content in ["424242", "434343", "EMBEDS-OF-THE-CLIENT", "base64", "id-1"] {
            assert!(!item.contains(content), "{content} is in {item}");
        }

        let head = format!("{head:?}");
        assert!(head.contains("model: \"model\""), "{head}");
        assert!(!head.contains("ARGUMENT-OF-THE-CLIENT"), "{head}");
    }

    #[test]
    fn debug_of_a_frame_call_prints_no_header_value_no_query_and_no_data() {
        let head = FrameHead {
            verb: "POST".to_string(),
            path: "/v1/realtime".to_string(),
            query: Some("key=QUERY-OF-THE-CLIENT".to_string()),
            headers: vec![("authorization".to_string(), "Bearer SECRET".to_string())],
            model: Some("model".to_string()),
        };
        let printed = format!("{head:?}");
        assert!(printed.contains("\"/v1/realtime\""), "{printed}");
        assert!(printed.contains("has_query: true"), "{printed}");
        assert!(printed.contains("\"authorization\""), "{printed}");
        assert!(!printed.contains("SECRET"), "{printed}");
        assert!(!printed.contains("QUERY-OF-THE-CLIENT"), "{printed}");

        let frame = Frame {
            kind: FrameKind::Text,
            data: Bytes::from_static(b"BODY-OF-THE-CLIENT"),
            code: None,
            reason: None,
        };
        let printed = format!("{frame:?}");
        assert!(printed.contains("data_len: 18"), "{printed}");
        assert!(!printed.contains("BODY-OF-THE-CLIENT"), "{printed}");

        let reply = FrameReplyHead {
            status: 200,
            headers: vec![("set-cookie".to_string(), "session=SECRET".to_string())],
            subprotocol: None,
        };
        let printed = format!("{reply:?}");
        assert!(printed.contains("status: 200"), "{printed}");
        assert!(printed.contains("\"set-cookie\""), "{printed}");
        assert!(!printed.contains("SECRET"), "{printed}");
    }

    /// A plugin gives the chunks of the pipeline with no wrap, so the interface adds no copy
    /// and no allocation for a chunk on its way out.
    #[test]
    fn the_stream_out_of_a_token_call_is_a_stream_of_pipeline_chunks() {
        fn same_type<T>(_: PhantomData<T>, _: PhantomData<T>) {}
        same_type(
            PhantomData::<ReplyStream<<Tokens as Payload>::Out>>,
            PhantomData::<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>>,
        );
        same_type(
            PhantomData::<<Tokens as Payload>::ReplyHead>,
            PhantomData::<()>,
        );
    }

    #[tokio::test]
    async fn the_first_item_in_joins_the_head_and_the_stream_stays_with_the_plugin() {
        let request = media_request();
        let before = serde_json::to_value(&request).unwrap();
        let (head, first) = TokenHead::split(request);
        let second = TokenInput {
            token_ids: Arc::new(vec![9]),
            ..TokenInput::default()
        };
        let mut input: ItemStream<TokenInput> = futures::stream::iter([first, second]).boxed();

        let joined = head.clone().join_first(&mut input).await.unwrap();

        assert_eq!(serde_json::to_value(&joined).unwrap(), before);
        // A call with many items in reads the next items from the same stream.
        assert_eq!(*input.next().await.unwrap().token_ids, vec![9]);
        assert!(input.next().await.is_none());

        let Err(error) = head.join_first(&mut input).await else {
            panic!("a stream in with no item is an error");
        };
        assert_eq!(
            error.error_type(),
            crate::ErrorType::Backend(crate::BackendError::InvalidArgument)
        );
    }

    /// Gives each token ID of the first item in back as one chunk.
    struct Echo;

    #[async_trait]
    impl Serving<Tokens> for Echo {
        async fn call(
            &self,
            head: TokenHead,
            mut input: ItemStream<TokenInput>,
            _ctx: CallContext,
        ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
            let request = head.join_first(&mut input).await?;
            let chunks: Vec<Result<LLMEngineOutput, DynamoError>> = request
                .token_ids
                .iter()
                .map(|&id| {
                    Ok(LLMEngineOutput {
                        token_ids: vec![id],
                        ..Default::default()
                    })
                })
                .collect();
            Ok(((), futures::stream::iter(chunks).boxed()))
        }
    }

    #[tokio::test]
    async fn a_token_serving_object_is_called_through_the_entry() {
        let serving = EntryServing::Tokens(Arc::new(Echo));
        let EntryServing::Tokens(tokens) = &serving else {
            panic!("a tokens entry");
        };
        let (head, input) = TokenHead::split(request(vec![7, 8]));
        let ctx = CallContext::new(Context::new(()).context(), None);

        let ((), reply) = tokens
            .call(head, futures::stream::iter([input]).boxed(), ctx)
            .await
            .expect("the call is taken");

        let chunks: Vec<_> = reply.collect().await;
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].as_ref().unwrap().token_ids, vec![7]);
        assert_eq!(chunks[1].as_ref().unwrap().token_ids, vec![8]);
    }
}
