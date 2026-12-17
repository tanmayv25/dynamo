<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sidecars: Agent Guide

A sidecar is a Rust process that runs next to an inference engine and
translates between Dynamo and the native API of the engine. It is the sidecar
host of the engine connection interface: it runs one connection of an engine
plugin in a Dynamo worker. Anything that must be specialized to an engine
belongs in the plugin of the engine, so the frontend and the router can stay
engine-agnostic.

This directory has one sidecar: the SGLang sidecar. The code that translates is the plugin in `lib/backends/sglang` (`dynamo-sglang`). The sidecar crate here holds the command line and the launcher, and gives the plugin to the runner. This guide applies to the engine crate too; see [`lib/backends/AGENTS.md`](../backends/AGENTS.md).

## Layout

| Path | Contents |
|------|----------|
| `common/` | `dynamo-sidecar-common`: the code that each sidecar binary shares. It has the command line (`SidecarArgs`, `GrpcTransportArgs`), the runner (`run`), the startup error (`SidecarStartupError`) and jemalloc. The connection to the engine is `dynamo_backend_common::transport` |
| `sglang/` | `dynamo-sglang-sidecar`: the SGLang sidecar |
| `../backends/sglang/` | `dynamo-sglang`: the plugin that the SGLang sidecar hosts |
| `testkit/` | `dynamo-sidecar-testkit`: shared CPU integration tests, with real sidecar code against fake engines |
| `SUPPORT_NOTES.md` | User-visible limits; update it when you add or remove one |

A sidecar crate uses these folders: `src/` for code, `tests/` for the tests of
the executable, `deploy/` for Kubernetes manifests, and `launch/` for launch
scripts. Do not add new folders. Prefer a published contract crate
(`sglang-api-types`) to vendoring.

## How a sidecar runs

The `main` of a sidecar parses its command line, makes the plugin and an
`EngineTarget`, and calls `dynamo_sidecar_common::run(plugin, engine, target,
runtime, startup_deadline)`. `lib/sidecar/sglang/src/lib.rs` is the reference.
The runner does the rest, in this order:

1. It refuses a plugin that does not list `HostKind::Sidecar`, and calls
   `validate` of the plugin with the parameters of the target.
2. It starts the runtime, with the system status server.
3. It calls `connect` until the engine gives a connection or the startup
   deadline ends. An error with the class invalid argument ends the process at
   once.
4. It makes the accept checks, and writes the capability report to the log.
5. One `Worker` serves the entry of the connection, until a process signal
   stops it or the connection is lost.

The rules of the runner and of the `Worker` are in
[`lib/backends/common/AGENTS.md`](../backends/common/AGENTS.md).

## Writing sidecar code

- **Let the engine own engine values.** Prefer values the engine reports, such
  as block size, context limit, parsers and model aliases. Do not add new
  calculations in the sidecar, where the copy goes stale when the engine
  changes. If the engine does not expose a value, add it to the engine's API.
- **Shared sidecar behavior goes in `common/`; engine behavior stays in its crate.**
  For SGLang that crate is `lib/backends/sglang`, not the sidecar crate. Code that several engines share goes in `dynamo-backend-common` (the connection to the engine is `dynamo_backend_common::transport`), not in `common/`: an engine crate cannot depend on `dynamo-sidecar-common`.

## Testing

- **Test production code.** Integration tests fake only the engine.
  Production crates never depend on testkit.
- **Share the scenarios.** A scenario is generic over a fixture trait, so one
  scenario checks the same behavior on every backend that is enrolled in it.
  SGLang is the one backend that is enrolled.

| Test | What it is | Use it when | Where it lives |
|------|------------|-------------|----------------|
| Unit | Calls a real function directly, without an engine or sockets | The behavior needs no I/O: parsing, conversion, state changes | Beside the production code |
| Integration | Runs real sidecar code over real sockets against a **Mocker**, a CPU fake engine. No GPU or model | The behavior is between the sidecar and its engine, or about the sidecar process (startup, discovery, shutdown) | `testkit/tests/` |
| End-to-end | Runs the real frontend, sidecar and engine on a GPU | Only a real engine can prove it, such as KV transfer | `tests/serve/test_sidecar.py`, outside `lib/sidecar` |

### Unit tests

Add the test to the module's `#[cfg(test)] mod tests` or its existing
`*_tests.rs` child module. Reach private functions through `use super::*`; do
not make code public to test it.

### Integration tests

1. Pick the smallest fixture trait in `testkit/tests/support/mod.rs`:
   `SidecarFixture` for a connection of the plugin to the fake engine,
   `WireFixture` to observe scheduler work, `ProcessFixture` to launch a
   sidecar process.
2. Write the scenario once, as an async function generic over that trait, such
   as `async fn streaming<F: SidecarFixture>()`.
3. Enroll it for each backend: in `enroll_baseline!`
   (`sidecar_mocker_integration.rs`), or with a per-backend `#[tokio::test]`
   wrapper (`router_sidecar_mocker_integration.rs`).
4. Keep native protocol details in `tests/support/<backend>.rs`. Put a real
   backend difference in a named fixture value, not an `if backend` branch. A
   check that applies to one backend only is an explicit test for it.

To add a backend, implement its `Protocol` adapter and fixture in
`tests/support/<backend>.rs`, then enroll it.

A test of the sidecar host that needs no engine protocol uses the fake plugin
sidecar (`testkit/examples/fake_plugin_sidecar.rs`): the runner with
`FakePlugin` of `dynamo_backend_common::testing`.

### End-to-end tests

End-to-end tests live outside `lib/sidecar`, in `tests/serve/test_sidecar.py`.
They use the same config-and-payload format as the other serve tests:

- **Config.** Each `sidecar_configs` entry is a `SidecarConfig` that names a
  `launch/*.sh` script, the model, the environment and the pytest marks.
- **Payloads.** Each config's `request_payloads` are `BasePayload` objects: an
  HTTP request to the frontend and its expected result. Build them with the
  helpers in `tests/utils/payload_builder.py`.

`run_serve_deployment` starts the script once, then sends and validates each
payload in order. Prefer adding a payload to an existing config: each new
config costs minutes of engine startup. Add a config only for a new launch
script or topology. Check engine side effects with the metrics checker
(`SGLangMetricsChecker`); direct native-RPC clients belong in integration
tests.
