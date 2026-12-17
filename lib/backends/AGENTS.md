<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Backend crates: Agent Guide

An engine crate holds what Dynamo knows about one engine: the engine plugin that connects Dynamo to the engine, and the `/generate` format of the engine when it has one. `common/` is not an engine crate. It holds the engine connection interface and the two hosts that run a connection.

| Path | Crate | Contents |
|------|-------|----------|
| `common/` | `dynamo-backend-common` | The engine connection interface (`EnginePlugin`, `EngineConnection`, `Entry`, `Serving`), the registry of engine types, the sidecar host (`Worker`), the direct host (`direct`), and the worker-side services (admission gate, first token, KV publisher). Its rules are in [`common/AGENTS.md`](common/AGENTS.md). The rules below apply to the engine crates only. |
| `plugins/` | `dynamo-engine-plugins`, `dynamo-engine-catalog` | The engine types that Dynamo ships, and the catalog slot that a custom image replaces. Read [`plugins/AGENTS.md`](plugins/AGENTS.md) to add an engine as a plugin. |
| `sglang/` | `dynamo-sglang` | `SglangPlugin`, the plugin of the `sglang` engine type (`plugin`). Its connection serves the native gRPC server of SGLang, or the native HTTP encoder of SGLang for the encode role. The crate also holds the `/generate` format of SGLang (`generate_format`). |
| `vllm/` | `dynamo-vllm` | The `/generate` format of vLLM (`generate_format`). The crate has no engine plugin. |
| `DESIGN.md`, `design/` | | The design of the engine connection interface, and its figures. |
| `demo/` | | The demonstration script (`run.sh`) and its guide: the one `sglang` plugin on the sidecar host and on the direct host, with a fake SGLang server. |

In an engine crate, the plugin is the code that translates between Dynamo and the native API of the engine: discovery, transport, and the conversion of requests and responses. The sidecar crate in `lib/sidecar/<engine>` holds the command line and the launcher, and gives the plugin to the sidecar host.

- **Engine changes go here, not in the sidecar crate.** A new engine setting is a field of the options type of the crate (`SglangEngineOptions`). Its sidecar flag goes in `lib/sidecar/<engine>/src/args.rs`, and `engine_options()` maps it. The sidecar makes the plugin from the options, so the setting is also a field of `<Engine>Parameters` in `src/plugin.rs`: `from_options` reads it and `apply` writes it back. Both destructure every field, so a setting that the parameters do not carry does not compile, and the test `parameters_carry_every_sidecar_setting_into_the_connect_options` of the plugin checks the values.
- **Follow the sidecar guide.** [`lib/sidecar/AGENTS.md`](../sidecar/AGENTS.md) has the rules for engine code and for unit, integration and end-to-end tests. Integration tests stay in `lib/sidecar/testkit/tests/`.
- **No `clap`, no `dynamo-sidecar-common`, and no sidecar crate (`dynamo-<engine>-sidecar`) in an engine crate.** The connection to the engine (endpoints, gRPC channel pool, gRPC status mapping, `Struct` <-> JSON) is `dynamo_backend_common::transport`. The settings reach the plugin as `EngineParameters`, so the direct host, which has no command line of the engine, connects the same plugin as the sidecar.
- **Read `target.host` in one place.** A plugin reads the host of its target only for what depends on the process that hosts the engine, such as an address that a peer dials.
