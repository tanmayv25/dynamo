---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Mocker Backend (Rust)
---

The mocker backend is the example of an engine plugin. It wraps the
`dynamo-mocker` scheduler in an engine plugin of the connection interface of
[`dynamo-backend-common`](https://github.com/ai-dynamo/dynamo/tree/main/lib/backends/common/),
and runs it on the sidecar host.

One scheduler drives each request in flight: each forward pass gives one token
for each active sequence, at the pace of the performance model of the mocker.
Use the example as a template for a plugin of your own, and as an engine for
AIPerf and end-to-end pipeline tests that need no GPU.

The example does not model KV events, forward-pass metrics or the bootstrap of
disaggregated serving. The mocker engine in `lib/mocker/engine`
(`dynamo-mocker-engine`) has those.

## Quick demo (docker compose)

One command starts NATS, etcd, the Dynamo frontend, and the mocker
backend. Each image is built from the source of this repository:

```bash
cd lib/backends/common/examples/mocker
docker compose up --build
```

The first `up` is slow. It builds the Rust image and downloads the Qwen3
tokenizer from HuggingFace. Later runs use the layer cache of Docker and a
named volume for the HuggingFace cache.

In another terminal, send a chat completion:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
          "model": "mocker-model",
          "messages": [{"role": "user", "content": "hello"}],
          "max_tokens": 32
        }'
```

The response has random token IDs, detokenized through the vocabulary of Qwen.
It is not meaningful text. It shows that each stage of the pipeline is
connected.

Stop it with `docker compose down`. Add `-v` to remove the volume of the
HuggingFace cache. Set `HF_TOKEN` in your shell if HuggingFace limits your
downloads.

The compose file sets `DYN_LOG=debug` on the frontend and on the backend, for
the demo only.

## Build and run locally

```bash
cargo build -p dynamo-mocker-backend --release

# The frontend needs a tokenizer and a chat template for the chat and
# completions endpoints, so --model-path names an open HuggingFace repository.
./target/release/dynamo-mocker-backend --model-path Qwen/Qwen3-0.6B
```

The compose file gives the frontend and the backend a NATS server and an etcd
server through `NATS_SERVER` and `ETCD_ENDPOINTS`. Give a local run the same
services.

Options of the binary:

| Option | Default | What it sets |
|---|---|---|
| `--model-name` | `mocker-model` | The served name of the model. |
| `--model-path` | empty | A HuggingFace repository or a local path with the tokenizer and the chat template. With no value the worker registers the name only. |
| `--block-size` | the default of the mocker scheduler | The size of a KV cache block, in tokens. |
| `--num-gpu-blocks` | `16384` | The number of KV cache blocks. |
| `--max-num-seqs` | `256` | The most sequences that the scheduler runs at the same time. |
| `--max-num-batched-tokens` | `8192` | The most tokens of one forward pass. |
| `--speedup-ratio` | `1.0` | How much faster than the performance model the simulated forward passes run. |
| `--context-length` | `8192` | The context length that the entry advertises. |

The binary also has the options of `CommonArgs` of `dynamo-backend-common`,
for example `--namespace`, `--component`, `--endpoint` and
`--disaggregation-mode`.

## How the example uses the connection interface

| Unit | In `src/engine.rs` | What it does |
|---|---|---|
| `EnginePlugin` | `MockerPlugin` | `hosts` lists `HostKind::Sidecar` only: the engine is in the worker process. Each `connect` starts one scheduler and gives a connection. |
| `EngineConnection` | `MockerConnection` | It owns the scheduler. It gives one tokens entry. `close`, or the drop of the connection, stops the scheduler and ends each open stream with a `Cancelled` last chunk. It does not implement `lost`: the engine is in the process and has no loss to report. |
| `Entry` | made in `MockerPlugin::open` | A `Description` with `Shapes::ONE_IN_MANY_OUT` and a `TokenDescription`, a serving object, and one `KvEventSource::Push` whose `on_ready` does nothing. |
| `Serving<Tokens>` | `MockerServing` | `call` queues the request on the scheduler and gives one chunk for each forward pass. |

`src/main.rs` parses the command line (`MockerPlugin::from_args`), makes an
`EngineTarget` with `HostKind::Sidecar` and no address, and calls
`dynamo_sidecar_common::run`. The runner connects, writes the capability
report and serves the entry with a `Worker`.

Patterns of the example:

- One scheduler for many streams: a dispatcher task routes each signal of a
  forward pass to the channel of its request.
- `ActiveRequestGuard` removes the request from the map of active requests on
  each exit path of the stream: the end, a cancel, or a drop.
- The stream out uses a `biased` `tokio::select!` with `ctx.stopped()` first,
  so a cancel wins over a pending token.
- The release of the connection fires one token that each open stream
  selects on. It does not stop the context of a call: the context is the
  host's.
- An entry with the role prefill gives one last chunk with one token and
  `disaggregated_params`. An entry with the role decode refuses a request with
  no `prefill_result`.

The unit tests of the example run the conformance suite of a plugin
(`run_plugin_conformance`):

```bash
cargo test -p dynamo-mocker-backend
```

## Writing your own engine plugin

See [Writing Unified Backends](../../../../advanced-customizations/writing-custom-backends/writing-unified-backends.md).
The guide uses this example for the sidecar binary and for the conformance
test.

## Layout

```text
lib/backends/common/examples/mocker/
├── Cargo.toml
├── Dockerfile              # builds the mocker backend binary
├── Dockerfile.frontend     # builds the Dynamo frontend from source
├── docker-compose.yml      # NATS, etcd, the frontend and the backend
└── src/
    ├── main.rs             # the entry point: the plugin, the target, the sidecar runner
    └── engine.rs           # MockerPlugin, MockerConnection, MockerServing
```

## References

- Crate: [`lib/backends/common/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/backends/common/)
- Example source: [`lib/backends/common/examples/mocker/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/backends/common/examples/mocker/)
- Conformance suite: [`lib/backends/common/src/testing.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/common/src/testing.rs)
