# Dynamo Python Backend Helpers

`dynamo.common.backend` has the request and response types and the helper
functions that the in-process Python workers share: `dynamo.vllm`,
`dynamo.sglang`, `dynamo.trtllm` and `dynamo.triton`.

The package has no engine class and no worker. Each of those workers owns its
endpoint, its model registration and its request handlers.

- To connect an engine that runs in its own process, write an engine plugin in
  Rust. See
  [Writing Unified Backends](../../../../../docs/fern/pages/developer-guide/advanced-customizations/writing-custom-backends/writing-unified-backends.md).
- To write a Python worker, see
  [Writing Python Workers](../../../../../docs/fern/pages/developer-guide/advanced-customizations/writing-custom-backends/writing-python-workers.md).

## Files

| File | Contents |
|---|---|
| `__init__.py` | Exports `GenerateRequest`, `GenerateChunk`, `RawRequest` and `RawResponseChunk`. |
| `engine.py` | The request and response types of a generate handler, and `is_generation_stage`. |
| `health_check.py` | The canary helpers: build a canary payload, and detect a canary request. |
| `agent_context.py` | Read the agent context and the session id of a request. |
| `logprobs.py` | Read logprobs from the output of an engine, in the wire format of Dynamo. |
| `tests/` | Unit tests of `engine.py`, `health_check.py` and `logprobs.py`. |

## Request and response types

`engine.py` has two `TypedDict` types for a token generate handler. They name
the fields that each engine reads and writes. A `TypedDict` does not reject an
extra key at runtime, so keys of one engine pass through.

`GenerateRequest` is the request dict that a generate handler gets:

| Field | Contents |
|---|---|
| `token_ids` | The token IDs of the prompt. It is always present: the Rust preprocessor sets it. |
| `model` | The requested model name. An engine with dynamic LoRA reads it to select an adapter. |
| `sampling_options`, `stop_conditions`, `output_options` | Optional groups. Read them with `.get(key, {})`. |
| `require_reasoning` | A bool. The SGLang chat processor of the frontend sets it for a request that must reason. |
| `prefill_result`, `bootstrap_info` | Set on a decode request by the prefill router of the frontend. |
| `multi_modal_data`, `mm_processor_kwargs`, `mm_routing_info` | Set by the preprocessor of the frontend when the request has media. |
| `encoder_result` | The result of an encode worker. Its producer and its consumer own the schema. |
| `extra_args`, `routing` | More dicts of the request. |

`GenerateChunk` is one chunk that a token generate handler yields:

| Field | Contents |
|---|---|
| `token_ids`, `index` | Necessary in each chunk. Use `index=0` for a response with one choice. |
| `finish_reason` | Necessary in the last chunk. |
| `completion_usage` | Optional, in the last chunk. |
| `disaggregated_params` | In the last chunk of a prefill worker. The prefill router forwards it to the decode peer. |
| `encoder_result` | In the last chunk of an encode worker. |
| `log_probs`, `top_logprobs` | The logprobs of the chunk, in the order of `token_ids`. See [Logprob helpers](#logprob-helpers). |
| `engine_data` | A JSON object that goes to `LLMEngineOutput.engine_data` as it is. It has `prompt_logprobs` in the last chunk. |

`RawRequest` and `RawResponseChunk` are `dict[str, Any]` aliases for a request
that has no tokens, for example an image request: the OpenAI-shaped request
body, and one response object.

`is_generation_stage(disaggregation_mode)` is true for a worker role that gives
the token stream that the client sees: `DisaggregationMode.AGGREGATED` and
`DisaggregationMode.DECODE`.

## Canary helpers

A canary is a request that the runtime sends to an endpoint that has no
traffic, to see that it still answers. `health_check.py` has both sides.

| Name | What it does |
|---|---|
| `HEALTH_CHECK_KEY` | The key of the canary marker, `"_HEALTH_CHECK"`. It comes from `dynamo.health_check`. |
| `is_probe(request)` | True if the request has the marker with the value `True`. A handler calls it to skip the work that only a real request needs. |
| `build_health_check_payload(bos_token_id, *, extras=None)` | The canary payload of a token worker: one token, `max_tokens` 1, temperature 0. It merges `extras` into that default. |
| `build_raw_health_check_payload(payload)` | The canary payload of a worker whose requests have no tokens. `payload` is the request body. |
| `bos_token_id_or(tokenizer, default=1)` | The `bos_token_id` of a tokenizer, or of the tokenizer under its `.tokenizer`, or `default`. |
| `parse_health_check_payload_cli(value)` | Parses a canary payload that an operator gave as a JSON object or as `@/path/to/file.json`, and sets the marker. A value that is not valid logs a warning and gives `None`. |

Each builder applies the operator override and then sets the marker. The
override is the environment variable `DYN_HEALTH_CHECK_PAYLOAD` (a JSON object,
or `@/path/to/file.json`). If it is set, it replaces the whole payload, and an
empty object `{}` does too.

```python
from dynamo.common.backend.health_check import (
    HEALTH_CHECK_KEY,
    build_health_check_payload,
    is_probe,
)

# With DYN_HEALTH_CHECK_PAYLOAD not set.
payload = build_health_check_payload(
    bos_token_id=42, extras={"bootstrap_info": {"bootstrap_host": "fake"}}
)
assert payload["token_ids"] == [42]
assert payload[HEALTH_CHECK_KEY] is True
assert is_probe(payload)
```

`is_probe` reads the marker strictly: the string `"true"` and the integer `1`
are not the marker.

## Agent context helpers

| Name | What it does |
|---|---|
| `agent_context_from_request(request)` | The `agent_context` of the request if it is a mapping, or `None`. |
| `session_id_from_request(request)` | The `agent_context.session_id` of the request, with no space at its ends, or `None` if it is absent, empty or not a string. |

## Logprob helpers

vLLM and TensorRT-LLM give logprobs in `CompletionOutput.logprobs`. SGLang
gives them in `meta_info`. The helpers of `logprobs.py` turn the two forms into
one wire format on `GenerateChunk`: `log_probs` is a flat `list[float]`, and
`top_logprobs` is a list, for each token, of entries with `rank`, `token_id`,
`token`, `logprob` and an optional `bytes`.

| Name | What it does | Callers |
|---|---|---|
| `parse_logprob_options(output_options)` | `(logprobs, prompt_logprobs)` as non-negative integers. A field that is absent or not valid is `None`. | `dynamo.vllm`, `dynamo.sglang` |
| `extract_from_completion_output(output, num_output_tokens_so_far, tokenizer=None, *, fallback_to_first_on_missing=False, include_bytes=False)` | The logprobs of the new tokens of a `CompletionOutput`. It gives `(None, None)` if the logprob of a selected token is absent, so that the lists stay in the order of `token_ids`. | `dynamo.vllm`, `dynamo.trtllm` |
| `extract_prompt_logprobs_from_completion_output(output, tokenizer=None)` | The prompt logprobs of a `CompletionOutput`. Position 0 stays `None`. | `dynamo.trtllm` |
| `build_sglang_logprob_kwargs(output_options)` | The SGLang arguments `return_logprob`, `top_logprobs_num` and `logprob_start_len` for the output options of a request. | `dynamo.sglang` |
| `extract_from_sglang_meta(meta_info, *, return_tokens_as_token_ids=False, top_logprobs_num=None)` | The logprobs of the current chunk of an SGLang `meta_info`. | `dynamo.sglang` |
| `extract_prompt_logprobs_from_sglang_meta(meta, *, prompt_logprobs_count=None)` | The prompt logprobs of an SGLang `meta_info`. | `dynamo.sglang` |

## Tests

Run the tests from the root of the repository, with the Python bindings
installed:

```bash
python -m pytest components/src/dynamo/common/backend/tests
```
