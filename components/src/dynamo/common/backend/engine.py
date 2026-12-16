# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, TypedDict

from typing_extensions import Required

from dynamo.common.constants import DisaggregationMode

# ---------------------------------------------------------------------------
# Request / response contracts for a worker's generate handler
#
# These TypedDicts document the shared fields that all engines read/write.
# Engine-specific keys (output_options, guided_decoding internals, etc.)
# flow through naturally — TypedDict doesn't reject extra keys at runtime.
# ---------------------------------------------------------------------------


class GenerateRequest(TypedDict, total=False):
    """Inbound token request dict passed to a worker's generate handler.

    ``token_ids`` is always present (set by the Rust preprocessor).
    The remaining groups are optional — engines should access them
    defensively with ``.get(key, {})``.

    Disaggregated-serving keys (``prefill_result``, ``bootstrap_info``)
    are set by the frontend's PrefillRouter on decode requests.

    Multimodal keys (``multi_modal_data``, ``mm_processor_kwargs``,
    ``mm_routing_info``) are populated by the frontend preprocessor when
    the request carries media. ``encoder_result`` may be set by the frontend
    when forwarding a request from an Encode worker or by an application
    orchestrator before calling an Aggregated peer.
    ``encoder_result`` is deliberately opaque at this common layer; its
    producer and consuming engine own the concrete schema. All four are
    object-shaped (``dict``) by contract.

    ``model`` carries the requested model name (set by the Rust
    preprocessor). Engines that support dynamic LoRA read it to route a
    request to a loaded adapter.
    """

    token_ids: Required[list[int]]
    model: str
    sampling_options: dict[str, Any]
    stop_conditions: dict[str, Any]
    output_options: dict[str, Any]
    require_reasoning: bool
    prefill_result: dict[str, Any]
    bootstrap_info: dict[str, Any]
    multi_modal_data: dict[str, Any]
    mm_processor_kwargs: dict[str, Any]
    mm_routing_info: dict[str, Any]
    encoder_result: dict[str, Any]
    extra_args: dict[str, Any]
    routing: dict[str, Any]


class GenerateChunk(TypedDict, total=False):
    """Single chunk yielded by a worker's token generate handler.

    Every chunk must include ``token_ids`` and ``index``.
    Use ``index=0`` for single-choice responses. The final chunk must
    additionally include ``finish_reason``; ``completion_usage`` is
    optional (the OpenAI frontend aggregates it when present, and
    matches the Rust ``Option<CompletionUsage>`` /
    ``skip_serializing_if = "Option::is_none"`` semantics).

    Prefill terminals carry ``disaggregated_params`` for the
    PrefillRouter to forward to the decode peer. When the caller
    requested logprobs, chunks may also carry ``log_probs`` and
    ``top_logprobs`` aligned to ``token_ids`` — see
    :mod:`dynamo.common.backend.logprobs`.

    Encode terminals carry ``encoder_result`` (an opaque object the
    frontend forwards onto the downstream
    ``PreprocessedRequest.encoder_result``).
    """

    token_ids: Required[list[int]]
    index: Required[int]
    finish_reason: str
    completion_usage: dict[str, Any]
    disaggregated_params: dict[str, Any]
    encoder_result: dict[str, Any]
    log_probs: list[float]
    top_logprobs: list[list[dict[str, Any]]]
    # Forwarded verbatim to Rust `LLMEngineOutput.engine_data` as a
    # JSON object. Carries `prompt_logprobs` on the final chunk.
    engine_data: dict[str, Any]


# Raw (non-token) request/response: the OpenAI-shaped request body as a JSON
# ``dict``, and each response object as a ``dict``.
# Canonical field schemas: NvCreateImageRequest/NvImagesResponse in
# dynamo.common.protocols.image_protocol (videos: video_protocol).
RawRequest = dict[str, Any]
RawResponseChunk = dict[str, Any]


_GENERATION_STAGES = frozenset(
    {DisaggregationMode.AGGREGATED, DisaggregationMode.DECODE}
)


def is_generation_stage(disaggregation_mode: DisaggregationMode) -> bool:
    """Return whether a worker role emits the visible token stream."""
    return disaggregation_mode in _GENERATION_STAGES
