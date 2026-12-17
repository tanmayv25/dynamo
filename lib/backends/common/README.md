<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo Rust Backend (`dynamo-backend-common`)

`dynamo-backend-common` has the engine connection interface and the two hosts
that serve an engine through it.

An engine plugin connects Dynamo to one type of inference engine. The crate of
the plugin implements the interface. A host calls the plugin. The host owns
each other step: it connects, checks the connection, registers the model,
serves the requests and ends the connection.

This README is the guide for the author of an engine plugin.

| To read | Where |
|---|---|
| The rules of the design | [`../DESIGN.md`](../DESIGN.md) |
| The contract of this crate, for a change in the crate | [`AGENTS.md`](AGENTS.md) |
| A whole plugin, and tests that play the host | [`tests/connection_toy_plugin.rs`](tests/connection_toy_plugin.rs) |
| A plugin whose engine is in the process of the plugin, and its sidecar binary | [`examples/mocker/`](examples/mocker/) |
| A plugin for an engine with a native gRPC server, on the two hosts | [`../sglang/src/plugin.rs`](../sglang/src/plugin.rs) |

## What you write

A plugin crate implements three traits. Their names are in
`dynamo_backend_common::connection`, and the crate root re-exports them.

| Trait | You implement | One object for |
|---|---|---|
| `EnginePlugin` | `hosts` and `connect`. `validate` has a default | Each engine type |
| `EngineConnection` | `entries` and `close`. `lost` has a default | Each connection to one engine |
| `Serving<Tokens>` | `call` | Each entry: one model on the tokens payload |

A plugin crate also has one function that registers the engine type
([Register the engine type](#register-the-engine-type)).

The host owns the loop. A plugin has no code that connects again, no wait
between two `connect` calls, and no code that registers a model.

## The two hosts

| Host | `HostKind` | Process | Entry point |
|---|---|---|---|
| The sidecar host | `HostKind::Sidecar` | A worker process beside the engine | `dynamo_sidecar_common::run`, which gives the entry to a `Worker` |
| The direct host | `HostKind::Direct` | The frontend | `dynamo_backend_common::direct::serve_direct_engines` |

The code of a plugin is the same on the two hosts. `hosts()` lists the hosts
that the plugin supports. A host refuses a plugin that does not list its kind,
and makes no `connect`.

## A whole plugin

This is the toy plugin of [`tests/connection_toy_plugin.rs`](tests/connection_toy_plugin.rs).
It uses only public names of `dynamo-backend-common`. The crates `async-trait`,
`async-stream`, `futures`, `parking_lot`, `tokio` and `tokio-util` are
dependencies of the plugin crate.

The toy engine gives each token ID of the prompt back as one chunk. Two token
IDs are commands: at `HOLD` the engine holds the call open until its abort, and
at `FAIL` it fails the call. The engine "runs" until `engine_died` is cancelled.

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

pub const HOLD: u32 = 1000;
pub const FAIL: u32 = 1001;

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

The sections below give the rules of each part.

## `EnginePlugin`

```rust
#[async_trait]
pub trait EnginePlugin: Send + Sync + 'static {
    fn hosts(&self) -> &[HostKind];

    fn validate(&self, _parameters: &EngineParameters) -> Result<(), EngineParametersError> {
        Ok(())
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError>;
}
```

`hosts` lists the hosts that the plugin supports. List `HostKind::Direct` only
when the engine is built and tested for the direct host.

`validate` checks the parameters of the operator. The host calls it when it
starts, before a `connect`. An error stops the start of the host.

- Do not connect to the engine in `validate`.
- A plugin that takes no parameters calls `parameters.expect_none()`.
- A plugin that reads its parameters in `connect` reads them in `validate` too:
  `parameters.deserialize::<T>()`. Give `T` the attribute
  `#[serde(deny_unknown_fields)]`, so that a key with a wrong name is an error.
- `validate` gets the parameters only. A check that also reads the worker
  settings of the target (the role, for example) is in `connect`, with the
  class invalid argument.
- To refuse the parameters with a message of the plugin, return
  `EngineParametersError::new(message)`. A `DynamoError` converts to an
  `EngineParametersError`, so a check that returns a `DynamoError` can end
  with `?`: `Ok(parameters.validate()?)`.

`connect` connects to the engine of `target` and reads what it serves. The
host calls it each time it has no connection.

- It returns a whole connection or an error.
- Each call reads the engine again. No fact of an earlier connection stays.
- An error is normal while the engine starts. The host waits and calls
  `connect` again.
- An error with the class invalid argument is a configuration error
  (`dynamo_backend_common::error::invalid_argument`). The sidecar host exits.
  The direct host waits 30 s before the next `connect`.
- Give each error one class. An error with no class counts as cannot connect.
- It ends at `target.connect_timeout` at the latest. Give each wait inside
  `connect` the time that is left.
- The host can drop the future at an await: at the time limit, and when the
  host stops. Nothing that `connect` started can stay after the drop. Start a
  task after the last await, or give it a guard that stops it on drop.

On the direct host the plugin object lives through each connection. On the
sidecar host it lives for one connection.

### `EngineTarget`

| Field | What it is |
|---|---|
| `addresses` | The addresses of the engine. `target.url()` gives the first one, or an empty string. The plugin parses them |
| `parameters` | The settings of the operator: `EngineParameters`, a JSON object. `target.parameters_as::<T>()` reads them as the type of the plugin, and its error has the class invalid argument |
| `worker` | The worker settings of the host: `WorkerConfig`. Put them into each `Description`, with the facts of the engine filled in |
| `host` | The host that calls. Read it only for what depends on the process that hosts the engine, and read it in one place |
| `instance_id` | The id of the replica. It is the same for each entry of the connection |
| `connect_timeout` | The time limit of this `connect`: 30 s (`DEFAULT_CONNECT_TIMEOUT`), or less when the host has less time left |
| `runtime` | The runtime of the host (`DistributedRuntime`). Only the sidecar host sets it. It is for a plugin that runs a task of its own on the runtime of the worker. A plugin that needs it supports the sidecar host only. The SGLang plugin and the mocker example do not read it |

`EngineTarget` is `#[non_exhaustive]`. A test makes one with
`EngineTarget::new(address, host, worker)` and the `with_*` methods.

## `EngineConnection`

```rust
#[async_trait]
pub trait EngineConnection: Send + Sync + 'static {
    fn entries(&self) -> Vec<Entry>;

    async fn lost(&self) -> DynamoError {
        std::future::pending().await
    }

    async fn close(&self);
}
```

- `entries`: the host calls it one time, after `connect`. An `Entry` has parts
  that cannot be copied, so a second call gives an empty list. `EntryList`
  does this: make it with `EntryList::new(entries)` and return
  `self.entries.take()`.
- `lost` resolves one time: when the connection ends, or when what `connect`
  reported can be stale (the engine started again, or its identity changed).
  The default never resolves. The host drops the future when it stops for a
  different reason, so do not use `lost` to release a resource.
- `close` closes the client. It does not stop the engine. It has a time limit
  of 10 s. A second call does nothing. The host ends each open call before it
  calls `close`, so `close` does not end them.
- A host can drop a connection with no `close`. The connection must then
  release what it started. Put the release in the `Drop` of the connection
  type, or of a value that only the connection owns. A value that an entry
  shares lives as long as the host has the entry or an open call, so its
  `Drop` is too late.

## What goes in an `Entry`

An entry is one model on one payload. It has two necessary parts:

```rust
let mut description = Description::new("toy-model", target.worker.clone());
description.shapes = Shapes::ONE_IN_MANY_OUT;
let entry = Entry::new(description, EntryServing::Tokens(Arc::new(ToyServing)));
```

`Entry` and `Description` are `#[non_exhaustive]`: make them with `new`, then
set the fields and call the `with_*` methods.

### `Description`

The description is the data of the model card. It is true for the life of the
connection.

| Field | What to put in |
|---|---|
| `model` | The model id, for example the name of a Hugging Face repository. Not empty |
| `served_model_name` | The name that clients use, as the engine reports it |
| `model_aliases` | More names that clients can use |
| `runtime_data` | Facts of the engine that go into the runtime data of the model card as they are |
| `worker` | The worker settings of the target, with the facts of the engine filled in |
| `shapes` | The shapes that the entry serves. `Shapes::ONE_IN_MANY_OUT` for a tokens entry. The default has no shape, and the host rejects it |
| `release` | `ReleaseRule::EncoderResult` for an entry with the role encode that takes a request that releases an encoder result ([Roles](#roles)). The default is `ReleaseRule::None` |
| `tokens` | The facts of a tokens entry: `TokenDescription` |

`Description` has three more fields: `routing_policy`, `frames` (the facts of
a frames entry) and `tensor_model_config` (of a JSON entry). See
[Not built on this branch](#not-built-on-this-branch).

The served name is the first one that is set: `worker.served_model_name` (the
name of the operator), `served_model_name`, `model`
(`Description::served_name`).

`worker` is a `WorkerConfig`. The host reads these fields of it:

| Field of `worker` | What the host does with it |
|---|---|
| `namespace`, `component`, `endpoint` | The address of the endpoint. `endpoint` is the endpoint name of the entry. The direct host sets `namespace` to the namespace of the frontend. The sidecar host registers under `component` as it is; the direct host uses the component of the role ([Roles](#roles)) |
| `disaggregation_mode` | The role of the entry: aggregated, prefill, decode or encode ([Roles](#roles)) |
| `model_input` | `ModelInput::Tokens` for a tokens entry. The host rejects a different value |
| `endpoint_types` | The endpoint types of an aggregated or decode entry, for example `chat,completions` |
| `model_name` | A Hugging Face repository name or a local path that has the tokenizer and the chat template. Empty gives a model card with the name only. The direct host uses `model` when it is empty |
| `tool_call_parser`, `reasoning_parser`, `custom_jinja_template`, `structural_tag` | Go into the model card |
| `enable_kv_routing` | False: the host makes no publisher for the KV event sources |

### `TokenDescription`

Each field but `enable_eagle` is optional. A field that is `None` is not
advertised, and the router uses its default.

| Field | What it is |
|---|---|
| `context_length` | The longest context that the engine takes, in tokens |
| `kv_cache_block_size` | The size of one KV cache block, in tokens. KV-aware routing needs it |
| `total_kv_blocks` | The number of KV cache blocks of the engine |
| `max_num_seqs` | The most sequences that the engine runs at the same time |
| `max_num_batched_tokens` | The most tokens that the engine processes in one batched step |
| `max_gpu_lora_count` | The most LoRA adapters that the engine keeps on the GPU |
| `data_parallel_size`, `data_parallel_start_rank` | The data-parallel ranks of the entry. `None` means one rank, rank 0 |
| `enable_eagle` | The KV events of the engine have bigram keys (Eagle speculative decoding) |
| `bootstrap_host`, `bootstrap_port` | The bootstrap address that a prefill entry gives to its decode peer |

### Optional parts

| Part | Set it with | What the host does |
|---|---|---|
| `readiness` | `with_readiness(watch::Receiver<bool>)` | False is a hold: the router places no new call on the entry, open calls continue and the model card stays. `None` means always ready. If the sender is dropped, the last value stays |
| `kv_events` | `with_kv_events(Vec<KvEventSource>)` | One source for each data-parallel rank. Empty turns KV-aware routing off for the entry |

An engine on hold refuses a call that still arrives with the class worker
unavailable (`dynamo_backend_common::error::worker_unavailable`).

A hold says that the engine cannot take new work, but that what `connect`
reported is still true. If that can be stale, resolve `lost` instead.

`KvEventSource` has two forms:

- `KvEventSource::Zmq { .. }`: the engine publishes the events on a ZMQ
  socket, and the host subscribes to it.
- `KvEventSource::Push { on_ready, dp_rank }`: the plugin pushes the events.
  The sidecar host calls `on_ready` one time with its `KvEventPublisher`, when
  KV routing is on. `dp_rank` is the rank that the plugin publishes for.

| Field of `KvEventSource::Zmq` | What it is |
|---|---|
| `endpoint` | The address of the socket |
| `topic` | The ZMQ topic of the events |
| `dp_rank` | The rank that the socket publishes for |
| `image_token_id` | The image placeholder token of the model. The host uses it to make the events of a prompt with media equal to what the router hashes |
| `heartbeat_timeout` | The longest time with no message from the socket. After it the host clears what it knows of the blocks of the rank. `None` sets no limit |
| `idempotent_stores` | True when the engine sends one remove for a block, however many times it stored the block |

An entry with a KV event source must have a `kv_cache_block_size`. Give the
sources always: the host uses them only when KV routing is on.

The mocker example makes an entry with token facts and one pushed source
([`examples/mocker/src/engine.rs`](examples/mocker/src/engine.rs)):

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
    bootstrap_host: None,
    bootstrap_port: None,
});

let entry =
    Entry::new(description, EntryServing::Tokens(serving.clone())).with_kv_events(vec![
        KvEventSource::Push {
            on_ready: Box::new(|_publisher| Ok(())),
            dp_rank: DP_RANK,
        },
    ]);
```

An `Entry` has more optional parts (`loras`, `load`, `controls`, `canary`).
See [Not built on this branch](#not-built-on-this-branch).

## `Serving<Tokens>::call`

```rust
async fn call(
    &self,
    head: TokenHead,
    input: ItemStream<TokenInput>,
    ctx: CallContext,
) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError>;
```

The router calls it for each request that it places on the entry. Calls run at
the same time.

### The request

`head.join_first(&mut input).await?` gives the whole `PreprocessedRequest` of
the call. The head has the model, the sampling values, the stop rules, the
output options and the routing hints. The one item in has the token IDs and
the media.

### The stream out

- Each item is an `LLMEngineOutput` chunk or an error.
- The last item is a chunk with a finish reason, or an `Err`. No item follows
  it.
- The stream is `'static`: move what it needs into it.

```rust
use dynamo_backend_common::{chunk, LLMEngineOutput, LLMEngineOutputExt, usage};

// A chunk with one token.
yield Ok(chunk::token(id));

// The last chunk: the finish reason, the last tokens and the usage.
yield Ok(LLMEngineOutput::length()
    .with_tokens(vec![final_id])
    .with_usage(usage(prompt_len, n)));

// The last chunk after a cancel.
yield Ok(LLMEngineOutput::cancelled()
    .with_usage(usage(prompt_len, generated)));

// An error that keeps its class.
yield Err(dynamo_backend_common::error::invalid_argument("bad request"));
```

`LLMEngineOutput::stop()` and `LLMEngineOutput::error(message)` make the
other last chunks. The usage of the last chunk is optional.
`usage(prompt, completion)` computes the total.

In a debug build the call wrapper of the host panics when an item follows the
last item.

### Cancel and abort

The cancel is in the context. `ctx` gives `ctx.id()` (the request id),
`ctx.is_stopped()` and `ctx.stopped()`.

- The stream reads the cancel between two items. Then it gives a last chunk
  with the finish reason cancelled, and ends.
- If the engine has a call that stops a request, give it to the context with
  `ctx.on_abort(..)` before `call` returns. The host runs it after a cancel:
  one time at most for each cancel, with a time limit of 5 s. For a decode
  call the host runs it after the first chunk.
- The host does not run the abort when the stream is only dropped. Release
  what the call holds in the `Drop` of the stream, or of a guard that the
  stream owns.
- `ctx.inner_arc()` clones the runtime context for a task that lives longer
  than `call`.
- `ctx.is_probe()` is true for a canary call of the host.
- `ctx.metadata()` has the trace headers of the caller.
- `ctx.notify_first_token()` tells the host that the first token is out. It
  releases the held abort of a decode call. A plugin normally does not call
  it: the host does at the first chunk that has tokens. A plugin that sees the
  first token on a path of its own, after it gave the context away, takes a
  clone of `ctx.first_token_notifier()` and calls `notify()` on it. The signal
  fires one time for the call.

When the connection ends, the call wrapper of the host ends each open call
with an engine-shutdown error. A plugin does not make that error.

### Errors

Build an error with the constructors of `dynamo_backend_common::error`:
`invalid_argument`, `engine_shutdown`, `cannot_connect`, `connection_timeout`,
`stream_incomplete`, `worker_unavailable`, or `backend_error(kind, message)`
for a different `BackendError` category.

What the router does with the class of an error of `call`:

| Class | When | The router |
|---|---|---|
| Cannot connect, disconnected, connection timeout, response timeout, engine shutdown, stream incomplete, worker unavailable | Before the first item out: the engine did not take the call | Passes over the replica for the inhibition time of the runtime (5 s by default). A token request goes to a different replica |
| Worker overloaded | This replica is full | Passes over the replica for the overload time of the runtime (1 s by default). A token request goes to a different replica |
| Capacity exhausted, pool exhausted | Each replica is full | The client gets the error |
| Invalid argument | The request is wrong | The client gets the error |
| Engine shutdown, disconnected, stream incomplete | An `Err` item after the first item | A token request migrates to a different replica |
| Request cancelled, deadline exceeded | The call ends | The stream ends, and the router passes over nothing |

An error with no class counts as cannot connect.

A stream can also end with `Ok(LLMEngineOutput::error(message))`. That form
has no class.

## What the host does and when

| Step | The sidecar host | The direct host |
|---|---|---|
| Start | The runner checks that the plugin lists `HostKind::Sidecar`, then calls `validate`. An error ends the process. No runtime connection starts and no `connect` runs | `serve_direct_engines` checks that the plugin lists `HostKind::Direct`, then calls `validate`. An error fails the start of the frontend |
| Target | One target. The runner sets `host`, `instance_id` and `runtime` | One target for each listed engine. `instance_id` is a hash of the address. `runtime` is `None`. `worker` has the defaults and the namespace of the frontend |
| `connect` | The limit is 30 s, or the time that is left to the startup deadline | The limit is 30 s |
| An error of `connect` | Wait 1 s, then double, 30 s at most and never past the startup deadline. Then `connect` again. At the deadline the process ends with the last error | Wait 1 s, then double, 30 s at most. Then `connect` again |
| An invalid-argument error of `connect` | The process ends at once | The host logs the error, waits 30 s and calls `connect` again |
| Accept checks | The runner closes a rejected connection, and the process ends with the reason | The host closes a rejected connection, waits 30 s and calls `connect` again |
| Register | A `Worker` serves the entry: the model card, the endpoint on the request plane, the admission gate and the KV event publishers | The host puts the call wrapper of the entry into its dispatch, then registers the endpoint record and the model card in the discovery of the frontend process |
| Capability report | One log event for each entry, before the `Worker` starts | One log event for each entry, after the registration |
| Hold | The endpoint leaves discovery. The model card stays, and the open calls continue | The endpoint record leaves discovery. The model card and the dispatch entry stay, and the open calls continue |
| Loss | Withdraw, end the open calls, the grace period, `close`. The process ends with the error of `lost`, with the exit code 1. Its supervisor starts it again | Withdraw, end the open calls, `close`. Then wait and `connect` again, in the process |
| Stop of the host | Withdraw, the grace period, the drain of a prefill worker, `close` | The entry serves for the drain window of the HTTP service. Then withdraw and `close` |

### Accept checks

The host takes the entries one time and checks them
(`dynamo_backend_common::host::accept`).

The host rejects the connection when:

- a description has no served name or no shape;
- an entry has a KV event source and no `kv_cache_block_size`;
- a tokens entry has a model input that is not tokens;
- an entry with the frames payload or the JSON payload has a role that is not
  aggregated;
- two entries have the same endpoint name;
- no entry is on.

An entry is off when the host does not serve it. The connection is served if
exactly one entry is on. More cases are in
[Not built on this branch](#not-built-on-this-branch).

### Time limits

| Limit | Value | Constant |
|---|---|---|
| One `connect` | 30 s at most | `DEFAULT_CONNECT_TIMEOUT` |
| The timer of the host for one `connect` | The limit of the target and 1 s | `host::limits::CONNECT_TIMER_MARGIN` |
| The wait before the next `connect` | 1 s, then double, 30 s at most | `host::limits::FIRST_WAIT`, `LONGEST_WAIT` |
| The wait of the direct host after a rejected connection or a configuration error | 30 s | `host::limits::REJECTED_WAIT` |
| `close` | 10 s | `host::limits::CLOSE_LIMIT` |
| One run of the abort of a call | 5 s | |

### The capability report

The host writes one log event with the message `capability report` for each
entry each time it registers a connection. The event says what the host does
with the entry: each function is `on`, `on: <note>` or `off: <reason>`. Read it
to see that a part of your entry is used.

## Register the engine type

The plugin crate has one registration function. This is the function of the
SGLang plugin ([`../sglang/src/plugin.rs`](../sglang/src/plugin.rs)):

```rust
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(ENGINE_TYPE, Arc::new(SglangPlugin::default()))
}
```

The registry types are in `dynamo_backend_common::plugins`. A name that is
registered fails with `EnginePluginRegistryError::Duplicate`, and the first
plugin stays.

To link the plugin into an image:

- For an engine that Dynamo ships, call its `register` from `register` of
  `dynamo-engine-plugins` ([`../plugins/builtin/src/lib.rs`](../plugins/builtin/src/lib.rs)).
- For a private image, replace the crate `dynamo-engine-catalog`
  ([`../plugins/catalog/`](../plugins/catalog/)) with a crate whose `register`
  calls the `register` of each of its plugins.

### How the direct host finds the plugin

1. When the Python extension is imported, it makes one registry: the shipped
   engine types, then the catalog. It installs the registry with
   `dynamo_engine_plugins::install_engine_plugin_registry`.
2. The operator starts the frontend with
   `python -m dynamo.frontend --direct --direct-backend <name> --engine-url <url>`.
   `--direct-backend` has the default `sglang`. `--engine-url` can be repeated.
3. The frontend resolves `<name>` for `HostKind::Direct` from the installed
   registry. An unknown name, or an engine type that does not list the direct
   host, fails the start with the reason.
4. The frontend parses each `--engine-url` as a plaintext gRPC endpoint. The
   address of the target is its normal form: `http://HOST:PORT`, or
   `unix:///PATH`.
5. The frontend calls `serve_direct_engines` with one engine for each URL. The
   parameters are `EngineParameters::empty()`: the command line of the frontend
   has no argument for engine parameters.

## A sidecar binary

A sidecar binary links one plugin and calls the runner of the sidecar host. It
needs no registry.

```rust
pub fn run(
    plugin: Arc<dyn EnginePlugin>,
    engine: &str,
    target: EngineTarget,
    runtime: RuntimeConfig,
    startup_deadline: Duration,
) -> anyhow::Result<()>
```

This is the `main.rs` of the mocker example
([`examples/mocker/src/main.rs`](examples/mocker/src/main.rs)):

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

- `engine` is the engine type. The capability report names the engine by it.
- `target` has the address of the engine and the worker settings.
- `runtime` has the runtime settings: `WorkerConfig::runtime`.
- `startup_deadline` is the time that the engine has to give its first
  connection.
- Parse the command line before `run`, so that help and an argument error need
  no runtime.
- `dynamo_backend_common::CommonArgs` has the worker flags of a backend binary
  (`--namespace`, `--component`, `--endpoint`, `--endpoint-types`,
  `--disaggregation-mode` and more). `CommonArgs::worker_config()` gives the
  `WorkerConfig`. `dynamo_sidecar_common::SidecarArgs` has `CommonArgs`,
  `--grpc-endpoint` and the gRPC transport flags, for an engine with a gRPC
  server.
- `SIGTERM` and `SIGINT` stop the sidecar. The result is `Ok`.
- A lost connection gives the error of `lost`. The process then exits with a
  failure, and its supervisor starts it again.

The package of the mocker example is `dynamo-mocker-backend`. Its flags are
the flags of `CommonArgs` and `--model-name`, `--model-path`, `--block-size`,
`--num-gpu-blocks`, `--max-num-seqs`, `--max-num-batched-tokens`,
`--speedup-ratio` and `--context-length`:

```bash
cargo run -p dynamo-mocker-backend -- --model-path Qwen/Qwen3-0.6B
```

[`../../sidecar/sglang/src/lib.rs`](../../sidecar/sglang/src/lib.rs) is the
sidecar of an engine in a different process. It maps its command line to the
parameters of the plugin, and makes a plugin that holds them.

## Roles

The role of an entry is `description.worker.disaggregation_mode`
(`DisaggregationMode`): `Aggregated`, `Prefill`, `Decode` or `Encode`. A
sidecar binary gets it from `--disaggregation-mode` (`agg`, `prefill`,
`decode`, `encode`; environment variable `DYN_DISAGGREGATION_MODE`). A plugin
can set it from what the engine reports.

| Role | What the host registers | What the plugin does |
|---|---|---|
| `Aggregated` | The endpoint types of `endpoint_types` | Serves the whole request |
| `Prefill` | `ModelType::Prefill` and `WorkerType::Prefill`, whatever `endpoint_types` says. The bootstrap address, if `TokenDescription` has one | Gives a last chunk with `disaggregated_params` for the decode peer |
| `Decode` | The endpoint types of `endpoint_types` and `WorkerType::Decode` | Reads `request.prefill_result` |
| `Encode` | No endpoint type, and `WorkerType::Encode`. No local KV indexer | Gives one last chunk with an encoder result (`LLMEngineOutputExt::with_encoder_result`) and no tokens |

`--route-to-encoder` is valid for the roles aggregated and prefill only.

The component of the role: the direct host registers an entry under
`role.registration_component(worker.component)`. An aggregated entry keeps its
component, and each other role has a fixed one (`prefill`, `backend`,
`encode`). The sidecar host registers under `description.worker.component` as
it is. So a plugin that sets the role also sets `worker.component` to
`registration_component(..)`, as the SGLang plugin does.

An entry with the role encode also gets two calls that are not an encode:

- A request that releases an encoder result, when the entry has
  `ReleaseRule::EncoderResult`: `request.is_encoder_result_release()` is true
  after `join_first`. With `ReleaseRule::None` the call wrapper of the host
  refuses the request with an invalid-argument error.
- A canary call: `ctx.is_probe()` is true.

Each of them ends with one last chunk with no encoder result and no tokens.

The mocker example shows the prefill and decode sides of a plugin. The SGLang
plugin ([`../sglang/src/engine.rs`](../sglang/src/engine.rs)) has each role.

`PrefillResult` and `BootstrapInfo` are re-exported from the crate root.

## Run the conformance suite

The module `dynamo_backend_common::testing` is behind the cargo feature
`testing`. Add it as a dev-dependency:

```toml
[dev-dependencies]
dynamo-backend-common = { workspace = true, features = ["testing"] }
```

```rust
#[tokio::test]
async fn my_plugin_satisfies_the_contract() {
    let target = EngineTarget::new(engine_url, HostKind::Sidecar, WorkerConfig::default());
    run_plugin_conformance(&MyPlugin::default(), &target, ConformanceMode::Token)
        .await
        .expect("conformance");
}
```

`run_plugin_conformance(plugin, target, mode)` plays the host. It checks, in
this order:

1. `validate` takes the parameters of the target, and `connect` gives a
   connection that a host accepts, with one tokens entry whose model id is not
   empty and whose KV event sources have different data-parallel ranks.
2. One call gives a well-formed stream. For `ConformanceMode::Token` it is not
   empty, it has no error, exactly one last chunk is its last item, and the
   usage of the last chunk, if it has one, counts the tokens of the stream.
   For `ConformanceMode::Encode` it is one `Stop` chunk with an encoder result
   and no tokens.
3. Eight calls at the same time all end.
4. A call that is cancelled ends in 2 s with a `Cancelled` last chunk. The
   suite runs the abort of the call, as a host does.
5. `lost` did not resolve.
6. `close` ends in its time limit, two times.
7. A second `connect` gives the same data-parallel ranks, and `close` ends two
   times on that connection, which served no call.

A failure is a `ConformanceFailure` that names the check.

The engine must be up for the test. The mocker example connects to an engine
in the test process. The SGLang tests connect to a fake SGLang server
([`../../sidecar/testkit/`](../../sidecar/testkit/)).

More test support in the same module:

| Name | What it does |
|---|---|
| `token_call(serving, request, context)` | One token call on a serving object, with no host. It gives a `TokenCall`: the stream out, and `abort()`, which runs the abort that the plugin gave |
| `token_call_with_context(serving, request, ctx)` | The same, with a `CallContext` that the test made |
| `tokens_serving(&entry)` | The serving object of a tokens entry |
| `mock_context()` | A context for one call |
| `FakePlugin`, `FakeEntry` | A plugin whose engine is a script. The tests of the hosts use it |

## Telemetry

The call wrapper of the host opens a `tracing` span with the name
`engine.generate` for each call. On the sidecar host the span is a child of the
`handle_payload` span of the runtime. A span that the plugin makes while
`call` runs is a child of `engine.generate`.

OTLP trace export is off by default; see the
[OpenTelemetry environment variables](../../../docs/fern/pages/reference/observability/environment-variables.mdx#opentelemetry-traces-and-logs).
When no OTLP span exporter is installed, the call wrapper opens the span and
records none of the values of the stream out: `ttft_ms`, `output_tokens`,
`finish_reason`, `cancelled`, the `itl` values, and `error_kind` of an `Err`
item.

One case does not depend on the exporter. A stream out that is dropped before
its last item, or that ends with no last item, gets `cancelled = true`,
`finish_reason = Dropped` and the error status `stream dropped before
terminal`.

### `engine.generate` attributes

| Attribute | When | Source |
|---|---|---|
| `model`, `input_tokens`, `disagg_role` | At the start | The request and the role of the entry |
| `migration_trace_id`, `migration_span_id` | At the start, when the request has a predecessor | `PreprocessedRequest::migration_link` |
| `ttft_ms` | At the first chunk with tokens | The time of the call wrapper |
| `output_tokens` | At the last item | The sum of the tokens of the chunks |
| `finish_reason`, `cancelled` | At the last item | The last chunk and `ctx.is_stopped()`. `Dropped` and `true` for a stream out that has no last item |
| `avg_itl_ms`, `itl_p50_ms`, `itl_p99_ms`, `itl_max_ms` | At the last item | The times of the chunks with tokens |
| `error_kind` | At an error | `setup_failed` for an error of `call`. The `Debug` form of the `ErrorType` for an `Err` item, for example `Backend(InvalidArgument)` |

The call wrapper sets the error status of the span for an error of `call`. For
an `Err` item it sets the error status when it records the values of the
stream out.

When a request goes from one worker to the next one (prefill to decode, or a
migration), the `engine.generate` span of the next worker has an OpenTelemetry
link to the span of its predecessor. The call wrapper puts
`worker_trace_link` on the first chunk with tokens, and reads
`migration_link` of the request.

### Spans of the plugin

The call wrapper runs the future of `call` inside `engine.generate`. A
`tracing` span that the plugin opens while `call` runs is a child of
`engine.generate`. The host polls the stream out after `call` returns, outside
that future.

A span with a name that is known at compile time uses `tracing`
(`tracing::info_span!`). A span with a name that is made at run time uses
`dynamo_backend_common::telemetry::start_span(name)`. It opens an
OpenTelemetry span under the current `tracing` span and returns a `SpanGuard`:

| Method of `SpanGuard` | What it does |
|---|---|
| `set_attribute(key, value)` | Sets one attribute of the span |
| `add_event(name, attributes)` | Adds one event to the span |
| `close()` | Ends the span. The drop of the guard does the same |

The guard does nothing when the current `tracing` span has no OpenTelemetry
context.

- Use `.instrument(span)` on a future. Do not hold the guard of
  `span.entered()` across an `.await`.
- `tokio::spawn(fut.in_current_span())` keeps the span. The SGLang plugin does
  this for the task of an encode (`../sglang/src/encoder.rs`). A bare
  `tokio::spawn` does not keep it.
- For a call out that must carry the trace context, use
  `dynamo_runtime::logging::inject_trace_headers_into_map` or
  `get_distributed_tracing_context`.

## Not built on this branch

The hosts of this branch do less than the design
([`../DESIGN.md`](../DESIGN.md)). The capability report says so with these
words.

| Part of the interface | What the host does | Words of the capability report |
|---|---|---|
| An entry with the frames payload or the JSON payload | The entry is off. The host serves the tokens payload only | `frames_payload` and `json_payload`: `off: not built on this branch`. The entry: `off: the frames payload is not built on this branch`, `off: the JSON payload is not built on this branch` |
| A tokens entry that does not declare one item in and many items out | The entry is off | `off: the entry does not declare one item in and many items out; other shapes are not built on this branch` |
| An entry that also declares many items in | The host sends calls with one item in | Warning: `many items in: not built on this branch` |
| More than one entry that is on | The host rejects the connection | `more than one entry for each engine is not built on this branch` |
| A connection with no entries | The host rejects the connection | `a connection with no entries is not built on this branch`. Row `no_entries`: `off: not built on this branch` (sidecar host), `off: the direct host rejects a connection with no entries` (direct host) |
| `Entry::load` (`LoadSource`) | The host does not read it | Row `load`: `off: not built on this branch`. With no load source: `off: the entry has no load source; the host counts the calls in flight` |
| `Entry::controls` (`Controls`) | The host does not read it, and serves no route for it | Row `controls`: `off: not built on this branch` |
| `Entry::canary` (`Canary`) | The host does not send it. The sidecar host sends the canary of the operator when the health check is on and the payload is set | Row `canary`: `off: not built on this branch`, or `on: the payload of the operator` |
| `Entry::loras` (`LoraAdapter`) | The host does not read it, and makes no model card for an adapter | Row `lora_cards`: `off: not built on this branch`. Row `lora_load_stock_vllm`: `off: not built on this branch` |
| `KvEventSource::Push` on the direct host | The direct host rejects the connection when KV routing is on | `KV events that the plugin pushes are not built on the direct host on this branch` |
| A hold on the direct host | The direct host follows the readiness signal | Warning: `a held entry has no wake route on this branch` |
| A call of a session that is bound to the replica, while the entry is on hold | The design sends this call to the entry on hold. The host takes the endpoint record out of discovery while the entry is on hold, so the router places no call on the entry, also not a call of a bound session | The capability report has no row for it |
| `Description::routing_policy` | The host does not read it | The capability report has no row for it |
| The engines file of the direct host | The frontend reads no engines file. It takes one engine type (`--direct-backend`) and one address for each engine (`--engine-url`), and gives the plugin no parameters | The capability report has no row for it |

## File index

| Path | What it has |
|---|---|
| `src/connection/` | The interface: `plugin.rs` (`EnginePlugin`, `EngineTarget`, `HostKind`), `connection.rs` (`EngineConnection`, `EntryList`), `entry.rs` (`Entry`, `Description`, `TokenDescription`, `Shapes`, `KvEventSource`), `payload.rs` (`Tokens`, `TokenHead`, `TokenInput`), `serving.rs` (`Serving`, `CallContext`, `AbortSlot`) |
| `src/plugins.rs`, `src/plugins/resolve.rs` | The registry (`EnginePluginRegistry`, `EngineParameters`, the errors), and what only a host names |
| `src/host/` | What the two hosts share: `limits.rs`, `accept.rs`, `hosted.rs`, `report.rs` |
| `src/worker.rs` | `Worker`, `WorkerConfig`, `RuntimeConfig`: the sidecar host for one entry |
| `src/direct.rs` | The direct host: `serve_direct_engines`, `DirectEngineSpec`, `DirectEngineOptions`, `DirectDispatch` |
| `src/adapter.rs` | The call wrapper of a host |
| `src/engine.rs` | `chunk::token`, `LLMEngineOutputExt`, `usage`, and the re-exports of the request and chunk types |
| `src/error.rs` | `DynamoError`, `ErrorType`, `BackendError`, and the error constructors |
| `src/args.rs`, `src/disagg.rs`, `src/structural_tag.rs` | `CommonArgs`, `DisaggregationMode`, the `--dyn-structural-tag` value |
| `src/transport.rs`, `src/transport/` | The connection to the native server of an engine: `GrpcEndpoint`, `HttpEndpoint`, `GrpcTransportConfig`, `GrpcChannelPool`, the gRPC status mapping |
| `src/telemetry.rs` | `start_span` |
| `src/testing.rs` | The conformance suite and the fake plugin (feature `testing`) |
| `src/admission_gate.rs`, `src/first_token.rs`, `src/kv_publisher/` | The services of a worker next to its engine |
| `tests/connection_toy_plugin.rs` | A whole plugin, and tests that play the host |
| `examples/mocker/` | The mocker example: a plugin and its sidecar binary (`dynamo-mocker-backend`) |

## See also

- [`../DESIGN.md`](../DESIGN.md): the design of the engine connection interface.
- [`AGENTS.md`](AGENTS.md): the contract of this crate.
- [`../plugins/AGENTS.md`](../plugins/AGENTS.md): the registry crates.
- [`../../sidecar/AGENTS.md`](../../sidecar/AGENTS.md): the sidecar crates and their tests.
