# Backend Module

`dynamo.common.backend` has the request and response types and the helper
functions that the in-process Python workers share (`dynamo.vllm`,
`dynamo.sglang`, `dynamo.trtllm`, `dynamo.triton`). It has no engine class, no
worker and no entry point. See `README.md` for each name.

An engine that runs in its own process connects through an engine plugin in
Rust (`lib/backends/common`, the connection interface). Do not add an engine
interface to this package.

## Files

| File | Contents | Imported by |
|---|---|---|
| `__init__.py` | Exports `GenerateRequest`, `GenerateChunk`, `RawRequest`, `RawResponseChunk`. | `dynamo.vllm` (`GenerateRequest`) |
| `engine.py` | The two `TypedDict` types, the two raw aliases, `is_generation_stage`. | `dynamo.trtllm` (`is_generation_stage`) |
| `health_check.py` | `HEALTH_CHECK_KEY`, `is_probe`, `build_health_check_payload`, `build_raw_health_check_payload`, `bos_token_id_or`, `parse_health_check_payload_cli`. | `dynamo.triton` and `dynamo.vllm` (`is_probe`) |
| `agent_context.py` | `agent_context_from_request`, `session_id_from_request`. | `dynamo.trtllm` and `dynamo.vllm` (`session_id_from_request`) |
| `logprobs.py` | The logprob helpers for the vLLM and TensorRT-LLM output and for the SGLang `meta_info`. | `dynamo.vllm`, `dynamo.sglang`, `dynamo.trtllm` |
| `tests/` | `test_engine.py`, `test_health_check.py`, `test_logprobs.py`. | |

## Rules

- **Keep the package free of engine imports.** No module of the package
  imports an engine package. `logprobs.py` reads the output of an engine by
  attribute and by key, so it needs none. The tests that compare a helper with
  an engine handler are marked `vllm` or `sglang`, and skip when the engine is
  not installed (`pytest.importorskip`).
- **`GenerateRequest` and `GenerateChunk` are documentation types.** They are
  `TypedDict` with `total=False`. Only `token_ids` is necessary in a request,
  and only `token_ids` and `index` in a chunk. Add a field when more than one
  worker reads or writes it. A key of one engine needs no field.
- **The canary marker has one source.** `HEALTH_CHECK_KEY` comes from
  `dynamo.health_check`, which takes it from the Rust constant
  `HEALTH_CHECK_KEY` in `lib/backends/common/src/connection/entry.rs`. Do not
  write the literal in a handler: call `is_probe(request)`.
- **`is_probe` is strict.** Only the bool `True` is the marker.
- **The operator override wins.** `build_health_check_payload` and
  `build_raw_health_check_payload` replace the whole payload with
  `DYN_HEALTH_CHECK_PAYLOAD` when it is set, also when it is `{}`, and then
  set the marker.
- **Logprob lists stay in the order of `token_ids`.** The Rust response
  builder reads `log_probs` and `top_logprobs` by position.
  `extract_from_completion_output` gives `(None, None)` for the whole chunk
  when the logprob of one selected token is absent. Do not return a shorter
  list.
- **Some names have no caller in the workers.** `build_health_check_payload`,
  `bos_token_id_or` and `parse_health_check_payload_cli` have no caller
  outside this package: `tests/test_health_check.py` tests them. Only a test
  of `dynamo.vllm` calls `build_raw_health_check_payload`. Only
  `session_id_from_request` calls `agent_context_from_request`. No module
  outside the package imports `GenerateChunk`, `RawRequest` or
  `RawResponseChunk`.

## Tests

```bash
python -m pytest components/src/dynamo/common/backend/tests
```

Run it from the root of the repository, with the Python bindings installed.
The markers of the three files are `unit`, `gpu_0` and `pre_merge`.
`test_engine.py` also has `unified`, and `test_logprobs.py` also has `core`.
