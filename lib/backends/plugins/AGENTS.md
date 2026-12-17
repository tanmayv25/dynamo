<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Engine plugins: Agent Guide

An engine plugin connects Dynamo to an inference engine that runs in its own process. It follows the router plugin layout (`lib/router/plugins/`): one API module, a crate of shipped plugins, and an empty catalog slot that a custom image replaces.

| Path | Crate | Contents |
|------|-------|----------|
| `../common/src/connection/` | `dynamo-backend-common` | The interface that a plugin implements: `EnginePlugin`, `EngineTarget`, `HostKind`, `EngineConnection`, `Entry`, `Description`, `Serving`, `CallContext`. |
| `../common/src/plugins.rs` | `dynamo-backend-common` | The registry: `EnginePluginRegistry`, `EnginePluginRegistryError`, `EngineParameters`, `EngineParametersError`. `plugins::resolve` (`../common/src/plugins/resolve.rs`) holds what only a host names: the resolution of an engine type to its plugin. |
| `builtin/` | `dynamo-engine-plugins` | `register` and `default_registry` list the engine types that Dynamo ships for a host that resolves them by name. The list has one engine type: `sglang`. The crate also holds the process-wide registry: `install_engine_plugin_registry`, and `engine_plugin_registry`, which gives `default_registry` when no registry is installed. Each engine owns its `register` in its own crate (`dynamo_sglang::plugin`). |
| `catalog/` | `dynamo-engine-catalog` | The catalog slot. Its `register` is empty. A custom image replaces this crate to add engine types. |

Each engine has one crate, `lib/backends/<engine>`. The crate holds the plugin and `plugin::register`. A plugin runs on two hosts:

- The direct host is the frontend with `--direct --direct-backend <name>`. It resolves the plugin by name from the registry, so the `register` of the engine is in `builtin/` or in a catalog crate.
- The sidecar host is the binary `dynamo-<engine>-sidecar` of `lib/sidecar/<engine>`. The binary makes the plugin itself and needs no registry. A sidecar is optional.

## Writing an engine plugin

1. Create a library crate that depends on `dynamo-backend-common`. The plugin imports `dynamo_backend_common::connection`, the registration code imports `dynamo_backend_common::plugins`, and the error constructors are in `dynamo_backend_common::error`. Do not import `plugins::resolve`.
2. Implement `EnginePlugin` on one type:
   - `hosts()` lists the hosts that the engine supports (`HostKind::Direct`, `HostKind::Sidecar`). The registry refuses an engine type that does not list the host that resolves it, and the sidecar runner refuses a plugin that does not list `HostKind::Sidecar`.
   - `validate(&EngineParameters)` refuses the settings of the operator that `connect` would refuse. Parse them with `expect_none()`, or with `deserialize` into a struct with `#[serde(deny_unknown_fields)]`. Refuse what serde cannot refuse too: `validate` of the SGLang plugin calls `validate()` of its transport settings. `validate` gets the parameters only. A check that reads the worker settings of the target, such as the role, is in `connect`, with the class invalid argument. A host calls `validate` before the first `connect`, so a bad setting fails the startup and needs no engine.
   - `connect(&EngineTarget)` dials `target.url()` and returns an `EngineConnection`. Its time budget is `target.connect_timeout`: each wait inside `connect` uses the time left, and the error at the limit has a class (`connection_timeout`, `cannot_connect`). A host drops the future of `connect` to cancel it, so nothing that `connect` started may stay alive after a drop at an await. Return an `invalid_argument` error for a configuration that no retry can repair: the sidecar host exits on it, and the direct host waits 30 s before the next `connect`.
3. The connection gives its entries one time (`entries()`), resolves `lost()` when the engine is gone, and releases what `connect` started in `close()`. A second `close` does nothing, and a connection that is dropped with no `close` releases the same things. An entry is a `Description` (the model, the worker settings from `target.worker` with what the engine reports, the token description, the shapes and the release rule) and a `Serving` object. An entry with ZMQ KV events gives its sources always: the host uses them only when KV routing is on.
4. `Serving<Tokens>::call` takes the whole request with `head.join_first(&mut input)`. It sets the abort of the call with `ctx.on_abort(..)` before it returns. The host notifies the first token at the first chunk that has tokens. A plugin that sees the first token on a path of its own takes the notifier with `ctx.first_token_notifier()`. The contracts are in [`../common/AGENTS.md`](../common/AGENTS.md). Run the conformance suite (`dynamo_backend_common::testing::run_plugin_conformance`, `testing` feature) against the plugin.
5. Add `pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError>`, which calls `registry.register(name, Arc::new(plugin))`. The registered plugin object reads the parameters of each target (`target.parameters_as::<T>()`).
6. Link it for direct mode: add its `register` to `builtin/src/lib.rs` for an engine that Dynamo ships, or to a replacement catalog crate for a private image. The frontend then serves `--direct --direct-backend <name> --engine-url <url>`. In direct mode the address of the target is the normal form of a plaintext gRPC endpoint (`http://HOST:PORT`, or `unix:///PATH`): the frontend parses every `--engine-url` as one before the plugin sees it (`direct_engine_specs` in `lib/bindings/python/rust/llm/entrypoint.rs`), so an engine with any other address, such as TLS or WebSockets, needs a frontend change first.
7. Optionally, build its sidecar on the same plugin. The sidecar crate under `lib/sidecar/<engine>` keeps its command line, maps its flags to the parameters of the plugin, makes a plugin that holds those parameters, and calls `dynamo_sidecar_common::run(plugin, engine, target, runtime, startup_deadline)`. It needs no registry: the binary links one engine. The runner calls `validate` of the plugin before it connects the runtime, and `connect` after. The SGLang sidecar also calls `options.validate()` before `run`: that call makes the checks that read the role, which `validate` of the plugin does not get.

Read `target.host` only for what depends on the process that hosts the engine, such as an address that a peer dials, and read it in one place.

`lib/backends/sglang/src/plugin.rs` is the reference, for both hosts. `SglangPlugin::default()` is the object in the registry: it reads `SglangParameters` from each target. `lib/sidecar/sglang/src/lib.rs` maps its command line to the same parameters with `SglangParameters::from_options` and makes `SglangPlugin::with_parameters(..)`, which does not read the parameters of a target. The plugin reads the host of the target in one function: it selects the address that a prefill engine advertises when the operator set no bootstrap host.

The frontend installs the shipped engine types and the catalog of the image when the Python extension is imported (`dynamo_engine_plugins::install_engine_plugin_registry`), beside its router plugins, and resolves `--direct-backend` from that registry. The frontend has no flag for engine parameters: it resolves and connects each engine with `EngineParameters::empty()`.

## Rules

- **List `HostKind::Direct` only once direct mode is built and tested for the engine.** Registering an engine type for a host is the claim that it works there: `--direct-backend` serves every engine type that lists `Direct`.
- **Names are unique.** A name that is already registered fails (`Duplicate`). The shipped engines register before the catalog, so a catalog cannot replace one.
- **`connect` bounds its own time and is safe to drop.** The direct host calls it again after each error and after each lost connection, with a wait between the calls. The sidecar runner calls it again until its startup deadline: an error at the deadline ends the process, an `invalid_argument` error ends it at once, and a shutdown signal during startup drops the future. Return a typed `DynamoError`, built with `dynamo_backend_common::error::{cannot_connect, connection_timeout, invalid_argument}`.
- **No `clap` in a plugin crate.** Settings come through `EngineParameters`. The sidecar crate of an engine under `lib/sidecar/<engine>` keeps its own command line.

## Test

```bash
cargo test -p dynamo-engine-plugins --lib --test install   # the shipped list, and installing the registry
cargo test -p dynamo-backend-common --lib plugins
cargo test -p dynamo-llm --test direct_engines    # the direct host, with plugins from the registry
cargo test -p dynamo-sidecar-testkit --test direct_sglang_mocker_integration   # the sglang plugin, resolved from the registry
cargo test -p dynamo-sidecar-testkit --test sglang_plugin   # the sglang plugin as a host drives it: budget, drop, close, abort
cargo test -p dynamo-sglang --lib plugin::   # the plugin: its parameters carry every sidecar setting, its `validate`, and what it reads from the host
cargo test -p dynamo-backend-common --lib -- transport::tests::as_parameters structural_tag   # the parameter types the plugins share
cargo test -p dynamo-sidecar-common --lib   # the runner of the sidecar host
```
