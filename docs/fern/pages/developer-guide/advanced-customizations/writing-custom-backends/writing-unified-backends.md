---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Writing Unified Backends
subtitle: Write an engine plugin in Rust with the engine connection interface
---

An engine plugin connects Dynamo to an inference engine. This guide shows how to
write one in Rust, with the engine connection interface of
[`dynamo-backend-common`](https://github.com/ai-dynamo/dynamo/tree/main/lib/backends/common).

One plugin serves the two hosts of Dynamo with the same code:

- The sidecar host is a worker process beside the engine. It registers the
  engine in discovery and serves the request plane.
- The direct host is the frontend. It connects to each engine itself
  (`python -m dynamo.frontend --direct`), with no process beside the engine.

The interface is a Rust interface. For a Python worker that owns its endpoint
and its request handling, see [Writing Python Workers](writing-python-workers.md).

Where to look:

- This guide: the steps to write a plugin.
- [`lib/backends/common/README.md`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/common/README.md):
  the reference of the crate.
- [`lib/backends/DESIGN.md`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/DESIGN.md):
  the rules of the interface.
- [`tests/connection_toy_plugin.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/common/tests/connection_toy_plugin.rs):
  a whole plugin for the tokens payload, and tests that play the host. The
  examples of the plugin, the connection and the serving object in this guide
  come from it.
- [`examples/mocker`](https://github.com/ai-dynamo/dynamo/tree/main/lib/backends/common/examples/mocker):
  a plugin with its sidecar binary. See [Mocker Backend (Rust)](../../knowledge-base/modular-components/backends/mocker/rust-backend.md).
- [`lib/backends/sglang/src/plugin.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/sglang/src/plugin.rs):
  the plugin of the `sglang` engine type, for the two hosts.

## What you write

The engine is a service. A plugin connects to it. The connection lists entries.
Each entry serves one model through one call.

| Unit | What it is | What you implement |
|---|---|---|
| `EnginePlugin` | One object for each engine type. It lives as long as the host. | `hosts`, `connect`, and `validate` if the plugin takes parameters |
| `EngineConnection` | One connection to one engine. | `entries`, `lost`, `close` |
| `Entry` | One model on one payload: a `Description`, a serving object and optional parts. | Nothing. You fill it in `connect` |
| `Serving<Tokens>` | The serving object of an entry with the tokens payload. | `call` |

The host owns the loop. A plugin has no code that connects again.

1. The host calls `EnginePlugin::connect`. An error says that the engine does
   not serve yet: the host waits and calls `connect` again.
2. The host takes the entries one time (`EngineConnection::entries`) and checks
   them. It makes one model card for the entry that it serves.
3. The router calls `Serving::call` for each request.
4. `EngineConnection::lost` resolves. The host withdraws the entry, ends the
   open calls, calls `EngineConnection::close` and connects again.

A token call takes a `PreprocessedRequest` and gives `LLMEngineOutput` chunks.
These are the types that preprocessing, routing and the frontend use, so a
plugin has no translation layer.

## Create the crate

A plugin is a library crate of the Dynamo workspace. Each engine has one crate
for the plugin, and an optional crate for its sidecar binary:

```text
lib/backends/<engine>/    the plugin crate: the plugin and its `register`
lib/sidecar/<engine>/     the sidecar binary of the engine (optional)
```

`lib/backends/sglang` and `lib/sidecar/sglang` have this layout. The mocker
example keeps the plugin and the binary in one crate.

Add the crate to `members` in the `Cargo.toml` of the workspace. These are the
dependencies of the mocker example, without the lines that only its scheduler
needs:

```toml
[dependencies]
dynamo-backend-common = { workspace = true }
dynamo-sidecar-common = { workspace = true }

anyhow = { workspace = true }
async-stream = { workspace = true }
async-trait = { workspace = true }
clap = { version = "4", features = ["derive", "env"] }
tokio = { workspace = true }
tokio-util = { workspace = true }
tracing = { workspace = true }

[dev-dependencies]
dynamo-backend-common = { workspace = true, features = ["testing"] }
dynamo-runtime = { workspace = true }

futures = { workspace = true }
```

Only the sidecar binary needs `dynamo-sidecar-common`, `anyhow` and `clap`. The
cargo feature `testing` enables the conformance suite. The toy plugin of this
guide also uses `futures` and `parking_lot`, which are dependencies of the
workspace too.

A plugin imports the interface from `dynamo_backend_common::connection`, or
from the crate root, which re-exports each name. The error constructors are in
`dynamo_backend_common::error`. The registration code imports
`dynamo_backend_common::plugins`. The toy plugin has these imports:

```rust
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use dynamo_backend_common::connection::{
    CallContext, Description, EngineConnection, EnginePlugin, EngineTarget, Entry, EntryList,
    EntryServing, HostKind, ItemStream, ReplyStream, Serving, Shapes, TokenHead, TokenInput,
    Tokens,
};
use dynamo_backend_common::error::{cannot_connect, engine_shutdown, stream_incomplete};
use dynamo_backend_common::{DynamoError, LLMEngineOutput, chunk};
use futures::StreamExt;
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;
```

## Implement `EnginePlugin`

The toy engine gives each token ID of the prompt back as one chunk. Its plugin
has two fields that only the tests of the toy read: `engine_died` plays the
loss of the engine, and `closed_clients` counts each client that the plugin
closes.

```rust
#[derive(Default)]
pub struct ToyPlugin {
    pub engine_died: CancellationToken,
    pub closed_clients: Arc<AtomicUsize>,
}

/// The client of the toy engine. Its `Drop` closes it.
struct ToyClient {
    closed_clients: Arc<AtomicUsize>,
}

impl Drop for ToyClient {
    fn drop(&mut self) {
        self.closed_clients.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl EnginePlugin for ToyPlugin {
    fn hosts(&self) -> &[HostKind] {
        &[HostKind::Direct, HostKind::Sidecar]
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        if self.engine_died.is_cancelled() {
            return Err(cannot_connect(format!("no engine at {}", target.url())));
        }
        let mut description = Description::new("toy-model", target.worker.clone());
        description.shapes = Shapes::ONE_IN_MANY_OUT;
        let entry = Entry::new(description, EntryServing::Tokens(Arc::new(ToyServing)));
        let client = ToyClient {
            closed_clients: self.closed_clients.clone(),
        };
        Ok(Box::new(ToyConnection {
            entries: EntryList::new(vec![entry]),
            engine_died: self.engine_died.clone(),
            client: Mutex::new(Some(client)),
        }))
    }
}
```

`hosts` lists the hosts that the plugin supports. A host refuses a plugin that
does not list its kind when the host starts, and does not call `connect`. List
`HostKind::Direct` only for an engine that the frontend can reach at an
address. The mocker example has its engine in the worker process, so it lists
`HostKind::Sidecar` only.

The host gives `connect` an `EngineTarget`:

| Field | What it has |
|---|---|
| `addresses` | The addresses of the engine. `target.url()` is the first one. The plugin parses them. |
| `parameters` | The settings of the operator for this engine (`EngineParameters`). |
| `worker` | The worker settings of the host (`WorkerConfig`). The plugin returns them in each `Description`. |
| `host` | The host that calls: `HostKind::Direct` or `HostKind::Sidecar`. |
| `instance_id` | The id of this replica. |
| `connect_timeout` | The time limit of this `connect`. |
| `runtime` | The runtime of the host. Only the sidecar host sets it. |

Rules of `connect`:

- It returns a whole connection or an error. Nothing half-built crosses the
  interface.
- Each call reads the engine again. No fact of an earlier connection stays.
- An error is normal while the engine starts. The host waits and calls
  `connect` again: 1 s, then double, to 30 s at most.
- An error with the class invalid argument is a configuration error. The
  direct host logs the reason, waits 30 s and calls `connect` again. The
  sidecar host returns the error and the process exits.
- It ends at `target.connect_timeout` at the latest: 30 s at most
  (`DEFAULT_CONNECT_TIMEOUT`). Each wait inside `connect` uses the time that is
  left. The host stops a `connect` that is 1 s longer than the limit.
- The host can drop the future of `connect` at an await. The plugin must then
  release what it started. A task that `connect` starts lives on after the
  drop: start it after the last await, or give it a guard that stops it on
  drop.
- Read `target.host` only for what depends on the process that hosts the
  engine, for example an address that a peer dials. Read it in one place.

### Parameters and `validate`

`EngineParameters` has the settings of the operator for an engine type.
`validate` checks them when the host starts, before a `connect`. An error stops
the start of the host. The default accepts each parameter. A plugin that takes
no parameters calls `parameters.expect_none()` in `validate`.

The SGLang plugin reads its parameters into a type with
`#[serde(deny_unknown_fields)]`, so that a key with a wrong name is an error:

```rust
fn validate(&self, parameters: &EngineParameters) -> Result<(), EngineParametersError> {
    let parameters = match &self.parameters {
        Some(parameters) => parameters.clone(),
        None => parameters.deserialize()?,
    };
    Ok(parameters.validate()?)
}
```

`connect` reads the same parameters with `target.parameters_as::<T>()`. Its
error has the class invalid argument, so `connect` can return it as it is.
`validate` gets the parameters only. Make a check that also reads the worker
settings of the target, for example the role, in `connect`, with the class
invalid argument.

The plugin object in the registry (`SglangPlugin::default()`) reads the
parameters of each target. A sidecar binary can give the settings of its
command line to the plugin object itself (`SglangPlugin::with_parameters(..)`).
That plugin does not read the parameters of a target.

## Describe what the engine serves

`connect` makes one `Entry` for the model that the engine serves. An entry has
two necessary parts: a `Description` and a serving object. The mocker example
fills its description from its own settings:

```rust
let mut description = Description::new(self.model_name.clone(), worker);
description.served_model_name = Some(self.model_name.clone());
description.shapes = Shapes::ONE_IN_MANY_OUT;
description.tokens = Some(TokenDescription {
    context_length: Some(self.context_length),
    kv_cache_block_size: Some(self.engine_args.block_size as u32),
    total_kv_blocks: Some(self.engine_args.num_gpu_blocks as u64),
    max_num_seqs: (self.engine_args.max_num_seqs != usize::MAX)
        .then_some(self.engine_args.max_num_seqs as u64),
    max_num_batched_tokens: (self.engine_args.max_num_batched_tokens != usize::MAX)
        .then_some(self.engine_args.max_num_batched_tokens as u64),
    max_gpu_lora_count: None,
    data_parallel_size: None,
    data_parallel_start_rank: None,
    enable_eagle: false,
    // Mocker has no real KV transport, so it never advertises a
    // bootstrap address.
    bootstrap_host: None,
    bootstrap_port: None,
});
```

- `Description::new(model, worker)` takes the model id and the worker settings
  of the target (`target.worker.clone()`). The worker settings give the
  endpoint name, the endpoint types, the role, the path of the model files, the
  parsers and the chat template.
- `shapes` is necessary. `Shapes::ONE_IN_MANY_OUT` is one item in and a stream
  out: a chat or a completions call. The host rejects a description with no
  shape.
- The served name is the first one that is set: the name of the operator
  (`worker.served_model_name`), the name that the engine reports
  (`served_model_name`), then `model`. The host rejects an entry with no served
  name.
- `tokens` has the facts of a tokens entry. A field that is `None` is not
  advertised, and the router then uses its defaults.
- The role of the entry is `worker.disaggregation_mode`: aggregated, prefill,
  decode or encode. An entry with the role encode sets
  `release = ReleaseRule::EncoderResult`.

Give the entries to the connection in an `EntryList`. The host takes them one
time, and `EntryList::take` gives an empty list to a second call.

### Runtime data

`runtime_data` has facts of the engine that go into the runtime data of the
model card as they are. The SGLang plugin sets a key in this way:

```rust
description
    .runtime_data
    .insert("sglang_generate".into(), true.into());
```

To publish the log-probability limit of the engine, set the key `max_logprobs`
(`MAX_LOGPROBS_RUNTIME_KEY` of `dynamo-model-card`) to a non-negative integer.
The frontend then uses that limit for the model. See
[Log-probability limits](../../../reference/components/frontend-configuration.mdx#log-probability-limits).

### Optional parts of an entry

Each other part of an entry is optional. An engine gives only what it has. The
host reads the parts one time, when it registers the connection.

| Part | Builder | What it is |
|---|---|---|
| `readiness` | `with_readiness` | True while the engine takes new calls. False is a hold: the router places no new call on the entry, and the open calls continue. |
| `kv_events` | `with_kv_events` | Where the KV events of the entry come from. See [KV event sources](#kv-event-sources). |
| `loras` | `with_loras` | The LoRA adapters that the engine has now. |
| `load` | `with_load` | The load that the engine reports. |
| `controls` | `with_controls` | The controls and the updates of the engine. |
| `canary` | `with_canary` | One call that the host sends when the entry has no traffic. |

[Not built on this branch](#not-built-on-this-branch) lists the parts that a
host of this branch does not use.

A hold says that the engine cannot take new work now, and that what `connect`
reported is still true. An engine on hold refuses a call that still arrives
with the error class worker unavailable (`error::worker_unavailable`). If what
`connect` reported can be stale, resolve `lost` and do not hold.

## KV event sources

An engine gives its KV event sources on the entry: one `KvEventSource` for
each data-parallel rank. The host makes the publishers. A plugin does not make
a publisher.

`KvEventSource::Zmq` is for an engine that publishes the events on a ZMQ
socket. The host subscribes to it. The SGLang plugin makes one source for each
publisher that the engine reports:

```rust
let kv_events = kv_event_sources
    .into_iter()
    .map(|source| KvEventSource::Zmq {
        heartbeat_timeout: None,
        endpoint: source.endpoint,
        topic: source.topic,
        dp_rank: source.dp_rank,
        image_token_id: None,
        idempotent_stores: true,
    })
    .collect();
```

`KvEventSource::Push` is for an engine whose event API has no socket. When KV
routing is on, the sidecar host calls `on_ready` one time with its
`KvEventPublisher`. The plugin keeps the publisher and calls `publish` on it
for each event of the engine. The mocker example gives one pushed source whose
`on_ready` does nothing:

```rust
let entry =
    Entry::new(description, EntryServing::Tokens(serving.clone())).with_kv_events(vec![
        KvEventSource::Push {
            on_ready: Box::new(|_publisher| Ok(())),
            dp_rank: DP_RANK,
        },
    ]);
```

Rules:

- An entry with a source sets `kv_cache_block_size` in its `TokenDescription`.
  The host rejects a connection whose entry has a source and no block size.
- Two sources of one entry have different data-parallel ranks, and a second
  `connect` gives the same ranks. The conformance suite checks the two rules.
- Give the sources always. The host uses them only when KV routing is on
  (`WorkerConfig.enable_kv_routing`).
- An empty list turns KV-aware routing off for the entry.

[Not built on this branch](#not-built-on-this-branch) says what the direct
host does with a pushed source.

For the event types and the wire formats, see
[Publish KV Events](publish-kv-events.md).

## Implement `EngineConnection`

```rust
struct ToyConnection {
    entries: EntryList,
    engine_died: CancellationToken,
    // Only the connection owns the client. So a connection that the host drops with no
    // `close` closes the client too.
    client: Mutex<Option<ToyClient>>,
}

#[async_trait]
impl EngineConnection for ToyConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn lost(&self) -> DynamoError {
        self.engine_died.cancelled().await;
        engine_shutdown("the toy engine died")
    }

    async fn close(&self) {
        // The first call closes the client. A second call finds none.
        drop(self.client.lock().take());
    }
}
```

- `entries` gives the entries one time. The list is for the life of the
  connection.
- `lost` resolves one time: when the connection ends, or when what `connect`
  reported can be stale, for example when the engine started again. The host
  follows it while it serves. The default never resolves. The host drops the
  future when it stops for a different reason, so do not use it to release a
  resource.
- `close` closes the client. It does not stop the engine. The host calls it
  after a loss, when the host stops, and for a connection that it rejects. It
  has a time limit of 10 s. The host ends each open call before it calls
  `close`. A second call does nothing.
- If the host drops a connection with no `close`, the connection must release
  what it started. Put the release in the `Drop` of the connection type, or of
  a value that only the connection owns. A value that an entry shares lives as
  long as the host has the entry or an open call, so its `Drop` is too late.

## Implement `Serving<Tokens>`

The payload sets the four types of a call. For `Tokens` the head is a
`TokenHead`, one item in is a `TokenInput`, the reply head is `()` and one item
out is an `LLMEngineOutput`.

```rust
struct ToyServing;

#[async_trait]
impl Serving<Tokens> for ToyServing {
    async fn call(
        &self,
        head: TokenHead,
        mut input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        let request = head.join_first(&mut input).await?;
        let aborted = CancellationToken::new();
        let abort = aborted.clone();
        ctx.on_abort(move || {
            let abort = abort.clone();
            async move { abort.cancel() }
        });
        let reply = async_stream::stream! {
            for &token in request.token_ids.iter() {
                // Read the cancel between two chunks.
                if ctx.is_stopped() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                match token {
                    HOLD => {
                        tokio::select! {
                            _ = aborted.cancelled() => {}
                            _ = ctx.stopped() => {}
                        }
                        yield Ok(LLMEngineOutput::cancelled());
                        return;
                    }
                    FAIL => {
                        yield Err(stream_incomplete("the toy engine failed"));
                        return;
                    }
                    token => yield Ok(chunk::token(token)),
                }
            }
            yield Ok(LLMEngineOutput::stop());
        };
        Ok(((), reply.boxed()))
    }
}
```

`HOLD` and `FAIL` are two token IDs that the toy engine reads as commands: it
holds the call open until its abort, or it fails the call.

Rules of `call`:

- `head.join_first(&mut input)` takes the first item of the stream in and gives
  the whole `PreprocessedRequest` of a call with one item in.
- Calls run at the same time. No reply changes the state of an entry.
- The last item out is a chunk with a finish reason, or an `Err`. No item
  follows it. A debug build of the host panics on an item after the last one.
- A cancel is the context of the call. The stream out reads `ctx.is_stopped()`
  or `ctx.stopped()` between two items, and ends with
  `LLMEngineOutput::cancelled()`.
- If the engine has a call that stops a request, give it to the context with
  `ctx.on_abort(..)` before `call` returns. The host runs it after a cancel, at
  most one time for each cancel, with a time limit of 5 s. The host does not
  run it when the stream out is only dropped: release what the call holds in
  the `Drop` of the stream.
- When the connection ends, the host ends each open call with an
  engine-shutdown error. A plugin does not make that error.
- The stream out is `'static`: move what it needs into it.
- `ctx.id()` is the request id. `ctx.is_probe()` is true for a canary call of
  the host. `ctx.metadata()` has the trace context of the caller.

Helpers for the chunks, from `dynamo_backend_common`:

| Helper | What it gives |
|---|---|
| `chunk::token(id)` | A chunk with one token ID and no finish reason. |
| `LLMEngineOutput::stop()`, `length()`, `cancelled()`, `error(message)` | A last chunk with that finish reason. |
| `usage(prompt_tokens, completion_tokens)` | A `CompletionUsage` with the total. |
| `LLMEngineOutputExt::with_tokens`, `with_usage` | The chunk with token IDs, or with a usage. |

The usage of the last chunk is optional. If the chunk has one, its
`completion_tokens` must be equal to the number of token IDs of the stream.

## Errors

Give each error one class. The constructors are in
`dynamo_backend_common::error`: `invalid_argument`, `cannot_connect`,
`connection_timeout`, `engine_shutdown`, `stream_incomplete`,
`worker_unavailable`, and `backend_error(kind, message)` for a `BackendError`
kind with no constructor of its own.

| Where | Class | What the host or the router does |
|---|---|---|
| `connect` | Invalid argument | A configuration error. See [Implement `EnginePlugin`](#implement-engineplugin). |
| `connect` | Each other class | The engine does not serve yet. The host waits and calls `connect` again. An error with no class counts as cannot connect. |
| `call`, before the first item out | Cannot connect, disconnected, connection timeout, response timeout, engine shutdown, stream incomplete, worker unavailable | The engine did not take the call. The router passes over the replica for the inhibition time of the runtime (5 s by default). |
| `call`, before the first item out | Worker overloaded | This replica is full. The router passes over it for 1 s. |
| `call` | Invalid argument | The request is wrong. The client gets the error, and the router passes over nothing. |
| `call`, an `Err` item of the stream out | Each class | The stream ends. No item follows the `Err` item. |

When the migration of the frontend is on (`--migration-limit`, 0 by default), a
token request that fails with one of these classes goes to a different replica:
cannot connect, disconnected, connection timeout, response timeout, engine
shutdown, stream incomplete, worker unavailable, worker overloaded.

## Register the plugin for the direct host

The direct host resolves an engine type by name from the engine plugin
registry. Add a `register` function to the plugin crate. This is the one of the
SGLang plugin:

```rust
/// The engine type SGLang registers as.
pub const ENGINE_TYPE: &str = "sglang";

pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(ENGINE_TYPE, Arc::new(SglangPlugin::default()))
}
```

Call it from one of these two places:

- `register` in `lib/backends/plugins/builtin/src/lib.rs`
  (`dynamo-engine-plugins`), for an engine type that Dynamo ships. It lists
  `sglang`.
- `register` in `lib/backends/plugins/catalog/src/lib.rs`
  (`dynamo-engine-catalog`), for a custom image. The crate of the repository is
  empty. A custom image replaces it.

A name that is registered fails a second registration. The shipped engine types
register first, so a catalog cannot replace one.

The frontend then serves the engine type:

```bash
python -m dynamo.frontend --direct --direct-backend <name> --engine-url <url>
```

- An unknown name fails the start of the frontend, and the error lists the
  registered engine types. An engine type that does not list
  `HostKind::Direct` fails the start too.
- The frontend parses each `--engine-url` as a plaintext gRPC endpoint before
  the plugin gets it. `target.url()` is its normal form: `http://HOST:PORT`, or
  `unix:///PATH` for a Unix socket.
- The direct host gives the plugin empty parameters.
- For each `--engine-url` the host keeps one connection. After a loss it
  withdraws the entry, calls `close`, waits and calls `connect` again, in the
  frontend process.

See [Direct engine mode](../../../reference/components/frontend-configuration.mdx#direct-engine-mode)
for the options of the frontend.

## Build the sidecar binary

A sidecar binary makes the plugin and a target, and gives them to the runner
of the sidecar host, `dynamo_sidecar_common::run`. This is the `main.rs` of the
mocker example:

```rust
use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::connection::{EngineTarget, HostKind};

mod engine;

/// The engine type of the example. The capability report names the engine by it.
const ENGINE_TYPE: &str = "mocker";

/// The time that the engine has to give its first connection. The engine is in this process,
/// so its `connect` starts the scheduler and waits for nothing.
const STARTUP_DEADLINE: Duration = Duration::from_secs(30);

fn main() -> anyhow::Result<()> {
    // Parse here, so that an argument error needs no runtime.
    let (plugin, config) = engine::MockerPlugin::from_args(None)?;
    let runtime = config.runtime.clone();
    // The engine is in this process: the target has no address.
    let target = EngineTarget::new(String::new(), HostKind::Sidecar, config);
    dynamo_sidecar_common::run(
        Arc::new(plugin),
        ENGINE_TYPE,
        target,
        runtime,
        STARTUP_DEADLINE,
    )
}
```

The binary owns its command line. `CommonArgs` of `dynamo-backend-common` has
the options that each worker has, for example `--namespace`, `--component`,
`--endpoint`, `--endpoint-types` and `--disaggregation-mode`. Flatten it into
the `clap` arguments of the binary, and make the `WorkerConfig` of the target
with `CommonArgs::worker_config()`. A plugin crate that has no binary needs no
`clap`: its settings come through `EngineParameters`.

`run` does these steps:

1. It checks that the plugin lists the sidecar host, and calls `validate` with
   the parameters of the target. An error returns with no `connect`.
2. It starts the runtime, with the system status server.
3. The connect loop. One `connect` has the limit `min(30 s, the time left)`.
   After an error the runner waits 1 s, then double, to 30 s at most, and calls
   `connect` again. At the startup deadline it logs the last error and returns
   it. It returns a configuration error at once.
4. The accept checks. The runner closes a connection that it rejects, and
   returns the reason.
5. The capability report: one log event for each entry.
6. One `Worker` serves the entry.

How the process ends:

- SIGTERM or SIGINT stops the worker, and the result is `Ok`. The worker
  withdraws the endpoint, waits the grace period
  (`DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS`, 5 s by default) and calls
  `close`. A prefill worker also waits its drain time before `close`:
  `DYN_PREFILL_DRAIN_TIMEOUT_S` (30 s by default), and at most
  `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` less 5 s.
- When `lost` resolves, the worker logs `Engine lost; shutting down the
  worker`, withdraws the endpoint, ends the open calls, waits the grace period
  and calls `close`. The result of `run` is the error of `lost`. `main` returns
  it, so the process exits with a failure and its supervisor starts it again.

## Test the plugin

The module `dynamo_backend_common::testing` (cargo feature `testing`) has the
conformance suite of a plugin. The mocker example runs it in a unit test:

```rust
#[tokio::test]
async fn mocker_passes_conformance() {
    run_plugin_conformance(
        &test_plugin(),
        &target(DisaggregationMode::Aggregated),
        ConformanceMode::Token,
    )
    .await
    .expect("mocker backend must satisfy conformance");
}
```

`run_plugin_conformance(plugin, target, mode)` plays the host. It checks, in
this order:

1. `validate` takes the parameters of the target, and `connect` gives a
   connection that a host accepts, with one tokens entry whose model id is not
   empty and whose KV event sources have different data-parallel ranks.
2. One call gives a well-formed stream. For `ConformanceMode::Token` the
   stream is not empty, has no error, has exactly one last chunk with a finish
   reason, and the usage of that chunk counts the tokens of the stream. For
   `ConformanceMode::Encode` the stream is one `Stop` chunk with an encoder
   result and no tokens.
3. Eight calls at the same time all end.
4. A call that is cancelled ends in 2 s with a `Cancelled` last chunk. The
   suite runs the abort of the call, as a host does.
5. `lost` did not resolve.
6. `close` ends in its time limit, two times.
7. A second `connect` gives the same data-parallel ranks, and `close` ends two
   times on that connection.

A failure is a `ConformanceFailure` that names the check.

The same module has helpers for the tests of a plugin:

| Helper | What it does |
|---|---|
| `tokens_serving(&entry)` | The serving object of a tokens entry. |
| `token_call(serving, request, context)` | One token call as a host makes it. It gives a `TokenCall` with the stream out and `abort()`. |
| `mock_context()` | A context for one call that is not cancelled. |

Run the tests of the toy plugin and of the mocker example with:

```bash
cargo test -p dynamo-backend-common --test connection_toy_plugin
cargo test -p dynamo-mocker-backend
```

## Run it locally

The mocker example has a `docker-compose.yml` that starts NATS, etcd, the
frontend and the mocker backend. See
[Mocker Backend (Rust)](../../knowledge-base/modular-components/backends/mocker/rust-backend.md).
To run a plugin of your own in the same way, copy the `docker-compose.yml` and
the two Dockerfiles of the example and put your binary in the place of
`dynamo-mocker-backend`.

The runner reads the log filters from the environment variable `DYN_LOG`, for
example `DYN_LOG=info,dynamo_backend_common=debug`.

## Capability report

When a host registers a connection, it writes one log event for each entry,
with the message `capability report`. The event has the fields `engine`,
`instance_id`, `host`, `endpoint`, `model`, `payload`, `role`, `shapes`,
`entry`, `functions`, `operations` and `warnings`. `functions` is a JSON object
with one row for each function of the host. A row is `on`, `on: <note>` or
`off: <reason>`.

Read the report to see what the host does with the entry of your plugin. For
example, an entry with no readiness signal has the row
`"hold":"off: the entry has no readiness signal"`.

## Not built on this branch

The interface has more than the hosts of this branch use. The capability
report, or the reason of a rejected connection, names each of these. The last
row is a rule of the design that has no words in a host.

| What | What the hosts of this branch do |
|---|---|
| The frames payload and the JSON payload | An entry with one of them is off: `the frames payload is not built on this branch`, `the JSON payload is not built on this branch`. The hosts serve the tokens payload only. |
| More than one entry for each engine | The host rejects a connection with more than one entry that it can serve: `more than one entry for each engine is not built on this branch`. |
| A connection with no entries | The host rejects the connection: `a connection with no entries is not built on this branch`. |
| Other stream shapes | A tokens entry that does not declare one item in and many items out is off: `the entry does not declare one item in and many items out; other shapes are not built on this branch`. An entry that also declares many items in gets the warning `many items in: not built on this branch`. |
| The load source (`Entry::load`) | The hosts read no load source. For an entry that has one, the row `load` is `off: not built on this branch`. |
| The controls (`Entry::controls`) | The hosts read no controls. For an entry that has them, the row `controls` is `off: not built on this branch`. |
| The canary of the plugin (`Entry::canary`) | The hosts send no canary of the plugin. For an entry that has one, the row `canary` is `off: not built on this branch`. On the sidecar host, if the health check of the runtime is on (`DYN_HEALTH_CHECK_ENABLED`) and the operator set a canary payload (`DYN_HEALTH_CHECK_PAYLOAD`), the row is `on: the payload of the operator`. |
| The LoRA list (`Entry::loras`) | The hosts read no LoRA list. For an entry that has one, the row `lora_cards` is `off: not built on this branch`. The row `lora_load_stock_vllm` is `off: not built on this branch` for each entry. |
| KV events that the plugin pushes, on the direct host | With KV routing on, the direct host rejects the connection: `KV events that the plugin pushes are not built on the direct host on this branch`. The sidecar host makes the publisher. |
| A wake route for a held entry, on the direct host | An entry with a readiness signal gets the warning `a held entry has no wake route on this branch`. |
| A call of a session that is bound to the replica, while the entry is on hold | The design sends this call to the entry on hold. The hosts take the endpoint record out of discovery while the entry is on hold, so the router places no call on the entry, also not a call of a bound session. |

The words are in
[`host/report.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/common/src/host/report.rs)
and
[`host/accept.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/common/src/host/accept.rs).
[`lib/backends/DESIGN.md`](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/DESIGN.md)
has the rules of each of these functions.

## Checklist

- `hosts` lists only the hosts that the engine supports.
- `validate` refuses each parameter that `connect` refuses.
- `connect` keeps `target.connect_timeout`, gives each error one class, and
  leaves nothing behind when the host drops its future.
- The description has a shape, and a served name that is not empty.
- An entry with KV event sources has a KV block size.
- `call` reads the cancel between two items, ends with one last chunk, and
  gives the abort of the engine to `ctx.on_abort` before it returns.
- `close` does nothing at a second call, and the `Drop` of the connection
  releases the same things.
- The conformance suite passes.
