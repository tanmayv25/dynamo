<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sidecar testkit

The testkit holds the CPU integration tests of the sidecar host, of the direct host and of the SGLang plugin. They connect production code to local Mocker servers, which simulate engine responses without loading a model.

The testkit library owns request controls, bounded waits, stream collection,
assertions and server lifetime. The SGLang sidecar, the SGLang Mocker and the
protocol libraries are development dependencies used by the integration tests.
Production sidecars and Mockers do not depend on testkit. Backend fixtures live
in `tests/support/` and are local to the integration suite, rather than a
public fixture API.

| File of the library | What it has |
| --- | --- |
| `src/control.rs` | `Protocol`, `Controller`, `RequestPlan`, `RequestHandle`, `Event`: the plan and the observations of each request at the native protocol boundary |
| `src/fixtures.rs` | `Connected`: a connection of an engine plugin and its one tokens entry, taken as a host takes them. `request`, `collect`, `Outputs` |
| `src/assert.rs` | `terminal` and `failure`: the assertions on the outputs of a call |
| `src/server.rs` | `TestServer`: a local server on its own thread and runtime |
| `src/lib.rs` | `bounded`: a wait with a limit of 10 s |

Each top-level Rust file in `testkit/tests/` builds a separate test executable.
The files separate in-process calls of the plugin from child-process startup,
discovery and shutdown, and from a frontend that dials the engines itself.

## Integration tests

A Mocker is a CPU simulation of an inference engine. The tests run production
code over real sockets, but the Mocker supplies tokens and scheduler state
instead of loading model weights. Process tests additionally launch the actual
sidecar executable and use the production `Worker`, discovery and router. They
create their own local tokenizer files, file-backed discovery and TCP
connections; neither etcd nor NATS is required.

Each suite exercises a different request path:

- `sidecar_mocker_integration.rs` uses a backend fixture to connect the
  production plugin in the test process. The plugin sends native gRPC requests
  to a CPU Mocker.
- `router_sidecar_mocker_integration.rs` uses local discovery to find sidecar
  child processes and sends requests to them over TCP. Each sidecar calls a CPU
  Mocker over native gRPC. Handoff scenarios also use the production PrefillRouter.
  HTTP error scenarios additionally run the real frontend: native invalid-argument
  errors become HTTP 400, and failures after a token reaches the client become SSE
  errors without a successful finish. Both paths verify subsequent recovery.
  Some scenarios start the fake plugin sidecar in place of the SGLang sidecar.
- `sglang_sidecar_mocker.rs` connects the SGLang plugin in the test process to
  the SGLang Mocker server (`dynamo-sglang-mocker`) over gRPC.
- `sglang_plugin.rs` calls the SGLang plugin from `dynamo-sglang` as a host does:
  `connect`, the entries, `close` and the drop of a connection, against the fake
  SGLang server.
- `direct_sglang_mocker_integration.rs` runs a frontend in direct mode: the
  direct host resolves the `sglang` engine type from the engine plugin registry
  and connects the plugin in the test process, with no sidecar child process.
  The test sends HTTP requests through the real frontend and router to CPU
  Mockers over native gRPC.

The SGLang fixture is one Rust-server listener. `Fixture::start_node` starts the
listeners of one node, which share a controller and report one
`DeploymentInfo.node_listeners` table; each listener has its own Mocker
scheduler, KV-event publisher, Abort log, request log (`received`), health
control and optional HTTP peer. A single-listener fixture reports a one-entry
table.

The SGLang fixture owns its optional HTTP peer, discovery metadata and shutdown.
The peer imitates SGLang's Rust server: it serves no `/abort_request`, omits
empty `output_ids`, and its requests are aborted with the `sglang.api.v1` Abort
RPC, which the gRPC fixture records. The HTTP cancellation regressions use that
peer and the production plugin. They hold an admitted request before headers or
during streaming, then check targeted abort before disconnect, decode's drain
before abort, another request's isolation and recovery. A native HTTP endpoint
that never becomes ready leaves the connection on gRPC.

The controller sits at the native protocol boundary. Each request ID has its
own plan and observations, so a test can hold or fail one request while proving
that another still completes. Wait for controller events rather than guessing
when work has started. A token checkpoint counts native responses containing
tokens, not individual tokens: a response may contain several tokens. Compare
the sidecar output with the controller's observed token vector.

The local test server owns a dedicated thread and runtime. Shutting it down
also drops accepted connections and RPC handlers, even when a test retains live
clients. That makes peer-loss tests deterministic.

### The fake plugin sidecar

`examples/fake_plugin_sidecar.rs` is a sidecar whose engine is `FakePlugin` of
`dynamo_backend_common::testing`. It runs on `dynamo_sidecar_common::run`, the
runner that each sidecar uses, with the engine type `fake`. A process test
drives the fake engine with signals:

| Signal | The fake engine |
| --- | --- |
| `SIGUSR1` | The readiness of the entry goes false |
| `SIGUSR2` | The readiness of the entry goes true |
| `SIGHUP` | The connection is lost |

`cargo test` builds the example with the tests of the package. The variable
`DYNAMO_FAKE_PLUGIN_SIDECAR` gives a different path of the binary.

### What runs where

Each suite runs on a CPU.

| Suite | Scope |
| --- | --- |
| `sidecar_mocker_integration.rs` | The shared baseline, with SGLang enrolled: streaming, errors, cancellation, cleanup, release of active work after a cancel and after a consumer drop, request and logprob fields. SGLang only: native rejection, a malformed terminal response, peer teardown with live clients, shutdown during a pending health check, the Abort RPC, a native HTTP server that is never ready, a stalled `/server_info`, `--route-to-encoder` against an engine that is not language-only, HTTP cancellation, visible stop tokens, and engine loss. SGLang with one sidecar per node: Abort only on the owning listener, by the rid of that dispatch, for gRPC and native requests, and engine loss that names the DP rank of the lost listener |
| `router_sidecar_mocker_integration.rs` | SGLang sidecar processes: registration and error recovery, delayed and interrupted startup, cancellation, SIGTERM, frontend HTTP errors and recovery, the PrefillRouter handoff, request migration after an engine failure (before or after the first token) and after SIGTERM, model alias publication, native-health readiness, tokenizer and parser discovery, a changed role at startup, withdrawal and process exit on engine loss, the canary of the operator, the capability report in the log, and an encode sidecar. SGLang with one sidecar per node: the prefill rank and port through a real PrefillRouter under round-robin over two nodes, and withdrawal and process exit when one listener is lost. The fake plugin sidecar: a readiness that goes false takes the worker out of routing and a readiness that goes true puts it back, under round-robin and under KV routing; an engine loss after that fails the process |
| `sglang_sidecar_mocker.rs` | The SGLang plugin against the SGLang Mocker over gRPC: incremental tokens, logprobs and usage; prefill-to-decode handoff; abort releasing Mocker work; isolated cancellation and shutdown reaching gRPC streams; a language worker that generates from the result of an encode worker; stored and evicted KV block relay; the conformance suite of a plugin, for the token mode and the encode mode; the abort of one of two calls with one request id. One test is ignored: parity with a live SGLang engine, which `lib/mocker/servers/parity/run.py` runs |
| `sglang_plugin.rs` | The SGLang plugin against the fake SGLang server: the time budget of `connect` with a native HTTP server that is never ready and with a server that never answers; nothing left running after a `connect` that failed or was dropped; `close` two times and the drop of a connection; the KV event sources with KV routing off, and the capability report row; the abort of a call; the bootstrap host of a prefill engine for a direct target and for a sidecar target; the conformance suite of a plugin for the token mode |
| `direct_sglang_mocker_integration.rs` | A frontend in direct mode with the `sglang` engine type: round-robin reaches every engine; KV routing follows the KV events of the engines; disaggregated requests use the engines that report the prefill role and the decode role |

A generic scenario is reusable code, not evidence that every backend runs it.
SGLang is the one backend that is enrolled in the shared wire and process
scenarios.

The alias and health-publication scenarios use `DiscoveryFixture` controls. SGLang uses its native HealthCheck RPC. Separate tokenizer discovery and a changed engine role are explicit SGLang tests, not generic scenarios.

The CPU handoff scenario checks that the prefill request and the decode request of SGLang carry the same bootstrap host, port and room. CPU handoff cancellation holds the peers before Mocker admission; it proves transport cleanup and recovery, not native scheduler or transfer cleanup. A Mocker cannot prove that a real engine accepts the serialized request, executes a structured-output constraint, releases its real scheduler work, or transfers GPU KV cache.

### Adding an integration test

1. Choose the suite. Native RPC behavior of the plugin belongs in
   `sidecar_mocker_integration.rs`; `Worker`, discovery or process lifetime
   belongs in `router_sidecar_mocker_integration.rs`.
2. For shared behavior, write a scenario accepting only its fixture type. Use
   `SidecarFixture` for a connection of the plugin to the fake engine,
   `WireFixture` when a test must observe active scheduler work, and
   `ProcessFixture` when it launches a sidecar child. The alias and readiness
   controls of `DiscoveryFixture` keep protocol messages in the backend's
   support file, so another backend can enroll without copying the scenario
   body.
3. Register common baseline scenarios once in the small enrollment macro
   (`enroll_baseline!`). The macro produces a separate ordinary Tokio test for
   every scenario. The macro only declares tests; it does not run or select
   them dynamically. A new baseline is therefore included for every enrolled
   backend.
4. Put a genuine difference in a named fixture value, such as whether
   `generate()` waits for response headers. Keep checks meaningful for each
   backend: SGLang starts its lazy RPC when the response stream is polled.
   A check that describes the protobuf fields or the errors of one backend
   belongs in an explicit test of that backend, not in an optional callback or
   a no-op fixture method.
5. Give faulted requests distinct IDs. Await the received/checkpoint/dropped
   event, assert the observed prefix and terminal or typed error, and prove
   scheduler/route release. Where recovery is part of the contract, send a
   healthy request through the same connection. Use bounded waits and preserve
   the independent-request assertions when testing cancellation.

To add a backend, implement its native `Protocol` adapter and `SidecarFixture`
in `tests/support/`, then enroll it through the existing macro. Its adapter must
observe actual native requests/responses and scheduler state. Implement the
additional wire or process contract only when enrolling those scenarios, and
run them before claiming coverage. Backend-specific assertions stay next to
that backend's explicit tests.

### Running CPU integration tests

Build the sidecar binary and run the testkit together from the repository root:

```sh
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  cargo test --locked -p dynamo-sglang-sidecar -p dynamo-sglang \
    -p dynamo-sidecar-testkit
```

`dynamo-sglang` holds the SGLang plugin that the sidecar hosts, and the unit tests of the plugin.

These suites need a Linux host with the repository's Rust build prerequisites,
permission to bind loopback sockets and spawn child processes, and writable
temporary storage. Running them needs no GPU, engine installation, model
download or external discovery service.

The process tests start the binary `dynamo-sglang-sidecar` from the build
directory. The variable `DYNAMO_SGLANG_SIDECAR` gives a different path. A
testkit-only command can pick up an older binary from the build directory.
Always build the sidecar package alongside testkit when validating source
changes. After that build, you can select a suite or test by name:

```sh
cargo test --locked -p dynamo-sidecar-testkit --test sidecar_mocker_integration
cargo test --locked -p dynamo-sidecar-testkit --test router_sidecar_mocker_integration
cargo test --locked -p dynamo-sidecar-testkit --test direct_sglang_mocker_integration
```
