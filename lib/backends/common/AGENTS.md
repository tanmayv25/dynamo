# Backend Common (Rust)

`dynamo-backend-common` has the engine connection interface, the two hosts that
serve an engine through it, and the services that run in a worker next to its
engine.

An engine plugin connects Dynamo to one engine type. Its crate implements
`EnginePlugin`, `EngineConnection` and `Serving<Tokens>`. A host calls them:

- The sidecar host: the runner of `dynamo-sidecar-common` makes the connection
  and gives its entry to a `Worker` (`src/worker.rs`), in a worker process
  beside the engine.
- The direct host (`src/direct.rs`): the frontend dials each engine itself and
  serves the entry in its own process.

A token call takes a `PreprocessedRequest` and gives `LLMEngineOutput` chunks:
the same types that the rest of the Rust pipeline uses.

[`../DESIGN.md`](../DESIGN.md) has the rules of the design. [`README.md`](README.md)
is the guide for the author of a plugin. This file is the contract of the
crate: read it before a change in the crate.

## Layout

| Module | Visible | What it has |
|---|---|---|
| `connection` | Public, re-exported at the crate root | The interface: `EnginePlugin`, `EngineTarget`, `HostKind`, `EngineConnection`, `EntryList`, `Entry`, `EntryServing`, `Description`, `TokenDescription`, `Shapes`, `ReleaseRule`, `KvEventSource`, `Payload`, `Tokens`, `Frames`, `Json`, `TokenHead`, `TokenInput`, `Serving`, `CallContext`, `AbortSlot` |
| `plugins`, `plugins::resolve` | Public | The registry: `EnginePluginRegistry`, `EngineParameters`, `EngineParametersError`, `EnginePluginRegistryError`. `plugins::resolve` has what only a host names: `EnginePluginRegistryHostExt::resolve` |
| `host` | Public | What the two hosts share: `limits` (the time limits and `Backoff`), `accept` (the accept checks), `hosted` (`connect_with_limit`, `HostedConnection`), `report` (`CapabilityReport`). `host::NOT_BUILT` is the text `not built on this branch` |
| `worker` | Public | `Worker`, `WorkerConfig`, `RuntimeConfig`: the sidecar host for one entry |
| `direct` | Public | The direct host: `serve_direct_engines`, `DirectEngineSpec`, `DirectEngineOptions`, `DirectDispatch` |
| `adapter` | Private | The call wrapper of a host: `EngineAdapter`, `JsonProbeAdapter` |
| `engine` | Public | `chunk::token`, `LLMEngineOutputExt`, `usage`, and the re-exports of the request and chunk types |
| `error` | Public | `DynamoError`, `ErrorType`, `BackendError`, and the error constructors |
| `args`, `disagg`, `structural_tag` | Public | `CommonArgs`, `DisaggregationMode`, `StructuralTagFlag` |
| `transport` | Public | The connection to the native server of an engine: `GrpcEndpoint`, `HttpEndpoint`, `GrpcTransportConfig`, `GrpcChannelPool`, the gRPC status mapping, `Struct` and JSON conversion. The feature `tonic-v14` adds `transport::v14` and the `_v14` codecs |
| `telemetry` | Public | `start_span` for a span with a name that is made at run time |
| `testing` | Public, behind the feature `testing` | The conformance suite of a plugin, one token call with no host, the fake plugin |
| `admission_gate`, `first_token`, `kv_publisher` | Public | [Worker-side services](#worker-side-services) |
| `metrics`, `publisher`, `rl`, `topology` | Private | The lifecycle gauges, the KV publisher setup of `Worker`, the RL endpoint, the topology of the worker |
| `validate` | Private, debug builds only | The stream validator of the call wrapper |

The crate never depends on `dynamo-llm`, `dynamo-mocker` or `dynamo-telemetry`.
`dynamo-llm` depends on this crate.

`examples/mocker/` is a workspace member of its own (`dynamo-mocker-backend`):
`autoexamples` is off.

## Worker-Side Services

This crate owns `admission_gate`, `first_token` and `kv_publisher` (with
`worker_query_endpoint`). Read [`src/kv_publisher/AGENTS.md`](src/kv_publisher/AGENTS.md)
before a change in `kv_publisher/`. Cross-process wire formats, subjects and
metrics follow the [N-2 rules](../../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility).

| Service | What it does | Who uses it |
|---|---|---|
| `admission_gate` | One admission gate for each backend worker. A request holds capacity from its admission to the end of its stream | `Worker` makes the gate for its component before it publishes the model, and wraps the call wrapper in an `AdmissionEngine`. A release request of an entry with `ReleaseRule::EncoderResult` passes a full gate. The canary of the operator calls the call wrapper directly, with no admission. The direct host has no admission gate |
| `first_token` | The first-token notification of a call: `FirstTokenNotifier`, `FirstTokenSource` | The call wrapper notifies at the first chunk with tokens. `Worker` makes a `FirstTokenSource` only when KV routing is on |
| `kv_publisher` | `KvEventPublisher`, the ZMQ listener and its recovery, the worker metrics publisher, the worker query endpoint | `Worker` makes one publisher for each `KvEventSource` of the entry (`publisher.rs`), when KV routing is on. A ZMQ source gets a subscriber. A pushed source gets the publisher through its `on_ready` |
| `metrics` (private) | The lifecycle gauges of the sidecar host: `cleanup_time_seconds`, `drain_time_seconds`, `model_load_time_seconds` | `Worker` sets `model_load_time_seconds` to the time of the `connect` that gave the connection |

## The interface

| Unit | Method | Rule |
|---|---|---|
| `EnginePlugin` | `hosts()` | The hosts that the plugin supports |
| | `validate(&EngineParameters)` | Checks the parameters of the operator. The default accepts each parameter |
| | `connect(&EngineTarget)` | Gives a whole `Box<dyn EngineConnection>` or a `DynamoError` |
| `EngineConnection` | `entries()` | The entries, one time. A second call gives an empty list |
| | `lost()` | Resolves one time, for the whole engine. The default never resolves |
| | `close()` | Closes the client. A second call does nothing |
| `Serving<P>` | `call(head, input, ctx)` | One call: `P::Head` and `ItemStream<P::In>` go in, `P::ReplyHead` and `ReplyStream<P::Out>` come out |

The payload sets the four types of a call:

| Payload | Head | Item in | Reply head | Item out |
|---|---|---|---|---|
| `Tokens` | `TokenHead` | `TokenInput` | `()` | `LLMEngineOutput` |
| `Frames` | `FrameHead` | `Frame` | `FrameReplyHead` | `Frame` |
| `Json` | `JsonHead` | `serde_json::Value` | `()` | `serde_json::Value` |

`Entry`, `Description` and `EngineTarget` are `#[non_exhaustive]`. A new
optional part of an entry is a new field with a `with_*` method.

## Rules that a plugin keeps

These rules are the contract between a plugin and a host. A change in a host
must keep them. The rustdoc of `src/connection/` has the same rules.

### `validate`

- It gets the parameters only, and does not connect to the engine.
- A plugin that reads its parameters in `connect` reads them in `validate`
  too, so that a wrong parameter stops the start of the host.
- A check that also reads the worker settings of the target is in `connect`,
  with the class invalid argument.

### `connect`

- It returns a whole connection or an error. Nothing half-built crosses the
  interface.
- Each call reads the engine again.
- An error says that the engine does not serve at this time. An error with the
  class invalid argument is a configuration error
  (`host::accept::is_configuration_error`: `ErrorType::InvalidArgument` or
  `ErrorType::Backend(BackendError::InvalidArgument)`).
- Each error has one class. An error with no class counts as cannot connect.
- It ends at `target.connect_timeout` at the latest.
- The host can drop the future at an await. The plugin must then release what
  it started. A task that `connect` starts lives on after the drop: start it
  after the last await, or give it a guard that stops it on drop.
- Read `target.host` only for what depends on the process that hosts the
  engine, and read it in one place. The SGLang plugin reads it one time, for
  the bootstrap host fallback of a prefill engine.

### The connection

- `entries()` gives the entries one time (`EntryList`).
- Two entries of one connection have different endpoint names.
- `lost()` resolves when the connection ends, or when what `connect` reported
  can be stale. The host drops the future when it stops for a different
  reason: `lost` releases no resource.
- `close()` closes the client and does not stop the engine. A second call does
  nothing. The host ends each open call before `close`.
- A connection that the host drops with no `close` releases what it started,
  in the `Drop` of the connection type or of a value that only the connection
  owns.

### An entry

- `Description::served_name()` is not empty.
- `Description::shapes` has at least one direction in and at least one
  direction out.
- A tokens entry has `ModelInput::Tokens`.
- An entry with a KV event source has a `kv_cache_block_size`.
- An entry gives its KV event sources always. The host uses them only when
  `worker.enable_kv_routing` is true.
- `readiness` false is a hold. An engine on hold refuses a call that still
  arrives with `ErrorType::WorkerUnavailable` (`error::worker_unavailable`).

### `call` on the tokens payload

- `head.join_first(&mut input)` gives the whole `PreprocessedRequest`. A
  stream in with no item is an invalid argument.
- The last item out is a chunk with a finish reason, or an `Err`. No item
  follows it.
- After a cancel the last chunk has the finish reason cancelled.
- An entry with the role encode gives one last chunk with an object
  `encoder_result` and no tokens. A release request
  (`request.is_encoder_result_release()`, only with
  `ReleaseRule::EncoderResult`) and a probe (`ctx.is_probe()`) end with one
  last chunk with no encoder result.
- The host calls the first-token notification at the first chunk with tokens.
  A plugin that sees the first token on a path of its own calls
  `ctx.notify_first_token()`, or `notify()` on a clone of
  `ctx.first_token_notifier()`. The signal fires one time for the call.
- The stream out reads `ctx.is_stopped()` or `ctx.stopped()` between two items.
- The plugin gives the abort of the call with `ctx.on_abort(..)` before `call`
  returns. An abort that the stream out gives later can be lost: `on_abort`
  then logs the warning `the abort of the call came after its cancel; the
  engine was not told to stop`.
- The host does not run the abort when the stream out is only dropped. The
  `Drop` of the stream releases what the call holds.
- The plugin does not make the engine-shutdown error of a connection that
  ends. The call wrapper does.
- The stream out is `'static`.

### Errors

Each error is a `DynamoError`. An error of a plugin uses
`ErrorType::Backend(BackendError::X)`. Build it with the constructors of
`error.rs`:

```rust
use dynamo_backend_common::BackendError;
use dynamo_backend_common::error::{backend_error, invalid_argument};

return Err(invalid_argument(format!("bad param: {reason}")));
return Err(backend_error(BackendError::Unknown, "engine returned no output"));
```

The constructors are `backend_error`, `invalid_argument`, `engine_shutdown`,
`cannot_connect`, `connection_timeout`, `stream_incomplete` and
`worker_unavailable`.

These errors of this crate do not use `ErrorType::Backend`:

- `error::worker_unavailable` builds `ErrorType::WorkerUnavailable`.
- `transport::cancelled(message)` builds `ErrorType::Cancelled`.
- The status mapping of `transport` (`status_to_dynamo`) gives
  `ErrorType::NotImplemented` for a gRPC `UNIMPLEMENTED` status. A gRPC
  `CANCELLED` status maps to `BackendError::Cancelled`.
- The direct dispatch (`direct.rs`) gives `ErrorType::CannotConnect` for an
  engine that is not serving, and `ErrorType::ResponseTimeout` when the engine
  does not open its stream out in the establish time limit of the request, as
  the request plane does.
- The admission gate gives `ErrorType::WorkerOverloaded` or
  `ErrorType::WorkerRankOverloaded` for a call that it refuses, and
  `ErrorType::Cancelled` for a call that was cancelled before the gate
  admitted it.

An error in the stream out has two forms:

- An `Err(DynamoError)` item. The class goes to the caller as it is.
- `Ok(LLMEngineOutput::error(message))`. This form has no class.

The error types of this crate that are not a `DynamoError` are not on the path
of a request:

- `EnginePluginRegistryError` and `EngineParametersError` (`plugins.rs`): the
  registration and the resolution of an engine type, when a host starts.
- `host::accept::Rejection`: why a host does not serve a plugin or a
  connection. As a `DynamoError` it has the class invalid argument.
- `testing::ConformanceFailure`: the result of the conformance suite.
- `RecoveryError` in `kv_publisher/zmq_recovery.rs`: private to its module.

### Output construction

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

`completion_usage` on the last chunk is optional. `usage(prompt, completion)`
computes `total_tokens`, and saturates on overflow.

## What a host does with a connection

`host/` has the code that the two hosts share. Change a rule there, and not in
one host.

### Accept checks (`host/accept.rs`)

| Case | What the host does |
|---|---|
| The plugin does not list the host kind | `accept_plugin` refuses the plugin: `the plugin does not support the {host} host`. No `connect` |
| `connect` gives an invalid-argument error | A configuration error: `is_configuration_error` |
| A description has no served name, or no shape | `accept` rejects the connection |
| A frames or a JSON entry has a role that is not aggregated | `accept` rejects the connection |
| An entry has KV event sources and no KV block size | `accept` rejects the connection |
| A tokens entry has a model input that is not tokens | `accept` rejects the connection |
| Two entries have the same endpoint name | `accept` rejects the connection |
| No entry is on | `accept` rejects the connection: `the connection has no entry that the host serves: {reasons}` |

After a rejection the host logs the reason and calls `close`. No entry of a
rejected connection is registered. `Accepted` has the entry that the host
serves (`served`) and each entry that is off (`off`).

### Time limits (`host/limits.rs`)

| Limit | Value | Constant |
|---|---|---|
| One `connect` | 30 s | `CONNECT_LIMIT`, which is `connection::DEFAULT_CONNECT_TIMEOUT` |
| The timer of the host for one `connect` | The limit of the target and 1 s | `CONNECT_TIMER_MARGIN` |
| The first wait before the next `connect` | 1 s | `FIRST_WAIT` |
| The longest wait before the next `connect` | 30 s | `LONGEST_WAIT` |
| The wait after a rejected connection or a configuration error | 30 s | `REJECTED_WAIT` |
| `close` | 10 s | `CLOSE_LIMIT` |
| One run of the abort of a call | 5 s | `ABORT_TIMEOUT` in `adapter.rs` |

`Backoff` gives the waits 1 s, 2 s, 4 s, 8 s, 16 s, 30 s, 30 s. `reset()` sets
the next wait to 1 s.

`host::hosted::connect_with_limit` calls `connect` under the timer of the
host. A plugin that keeps the limit returns its own error before the timer
ends. At the timer the host drops the `connect` and gives an error with the
class connection timeout: `connect to '{url}' did not end in {limit}; the host
stopped it`.

### The connection as a host holds it (`host/hosted.rs`)

`HostedConnection` holds the connection and its calls token. A clone is the
same connection.

- `close()` fires the calls token, then calls `close` of the plugin under
  `CLOSE_LIMIT`. `close` of the plugin runs one time for the connection. A
  later call waits for the first one and gives its outcome
  (`CloseOutcome::Closed` or `CloseOutcome::NotEnded`).
- The call wrapper ends each open call when the calls token fires.

### The call wrapper (`adapter.rs`)

`EngineAdapter` wraps the serving object of a tokens entry as an
`AsyncEngine`. The two hosts use it. For each call it does this, in order:

1. It checks a request with the release mark on the whole request. The entry
   must have the role encode and the release rule
   `ReleaseRule::EncoderResult`. If not, the error is `unsupported or
   malformed encoder result release`, with the class invalid argument.
2. It opens the span `engine.generate`.
3. It makes the `CallContext`, with the metadata of the request and the probe
   mark, and keeps a copy of the abort slot.
4. It splits the request (`TokenHead::split`) and calls `Serving::call` with
   one item in. An error of `call` goes to the caller as it is.
5. It starts the abort monitor. After a cancel (`stopped` or `killed` of the
   context) the monitor runs the abort slot, under `ABORT_TIMEOUT`. For a
   decode call it waits for the first chunk with tokens, so that the KV
   transfer of the prefill peer does not stay open. It runs no abort when the
   stream is dropped with no cancel.
6. In a debug build it wraps the stream in the validator (`validate.rs`). The
   validator panics when an item follows the last item, and when the last
   chunk of an encode call has no object `encoder_result`.
7. For each item it polls the stream of the plugin first, then the calls
   token. When the calls token fires and the client still waits, the call
   ends with the engine-shutdown error `worker shut down before the request
   finished`. A cancelled last item that the plugin gives because the
   connection ended becomes that error too. A client that stopped the call
   gets the end that the plugin gives.
8. At the first chunk with tokens it notifies the first token, records
   `ttft_ms`, and puts `worker_trace_link` on the chunk.

`JsonProbeAdapter` gives the canary of the operator a JSON surface on the same
call wrapper.

### The capability report (`host/report.rs`)

The host makes one `CapabilityReport` for each entry each time it registers a
connection, also for an entry that is off. `log()` writes one event with the
message `capability report`. The fields of the event are `engine`,
`instance_id`, `host`, `endpoint`, `model`, `payload`, `role`, `shapes`,
`entry`, `functions`, `operations` and `warnings`.

`functions` is a JSON object with 16 rows, in the order of the table
"Functions for each host" of the design. Each value is `on`, `on: <note>` or
`off: <reason>`.

| Row | The sidecar host | The direct host |
|---|---|---|
| `tokens_payload` | `on` | `on` |
| `frames_payload` | `off: not built on this branch` | The same |
| `json_payload` | `off: not built on this branch` | The same |
| `connect_again` | `on: by a restart of the process` | `on: in the process` |
| `hold` | `on`, or `off: the entry has no readiness signal` | The same |
| `kv_events_zmq` | `on`, or `off: the entry has no KV event sources`, `off: the entry has no ZMQ KV event source`, `off: KV routing is off` | The same |
| `kv_events_pushed` | `on`, or `off: the entry has no pushed KV event source`, `off: KV routing is off` | `off: the entry has no pushed KV event source`, or `off: KV routing is off`. An entry that is off with a pushed source and KV routing on: `off: KV events that the plugin pushes are not built on the direct host on this branch` |
| `load` | `off: the entry has no load source; the host counts the calls in flight` | The same |
| `canary` | `on: the payload of the operator`, or `off: the entry has no canary` | `off: the entry has no canary` |
| `controls` | `off: the entry has no controls` | The same |
| `lora_cards` | `off: the entry has no LoRA list` | The same |
| `lora_load_stock_vllm` | `off: not built on this branch` | The same |
| `admission_gate` | `on` | `off: the direct host has no admission gate` |
| `no_entries` | `off: not built on this branch` | `off: the direct host rejects a connection with no entries` |
| `drain` | `on: the grace period`, or `on: the grace period, and the drain of a prefill worker` | `on: the drain window of the HTTP service` |
| `shared_state` | `on: for token requests` | `off: each frontend has its own` |

The rows `load`, `canary`, `controls` and `lora_cards` have a different value
when the entry has the part: see [Not built on this branch](#not-built-on-this-branch).

### The sidecar host

The runner is `dynamo_sidecar_common::run` (`lib/sidecar/common/src/run.rs`).
One process hosts one engine through one connection.

1. The runner sets `target.host` to `HostKind::Sidecar`. It refuses a plugin
   that does not list the sidecar host, and calls `validate`. An error ends
   the process with no runtime connection.
2. The runtime starts, with the system status server. Its probes answer while
   the runner waits for the engine. The target gets the instance id (the
   connection id of the runtime) and the runtime handle.
3. The connect loop. One `connect` has the limit `min(30 s, the time left)` of
   the startup deadline. After an error the runner waits (`Backoff`), never
   past the deadline, and calls `connect` again. A configuration error ends
   the loop at once. At the deadline the runner returns the last error. A
   process signal cancels `connect` and the wait, and the result is `Ok`.
4. The accept checks. The runner closes a connection that it rejects and
   returns the reason.
5. The capability report: one log event for each entry.
6. `Worker::new(entry, connection)` takes the entry that is on.
   `run_with_drt` serves it.

What `Worker` does to serve the entry:

- It checks the model input and `route_to_encoder` against the role.
- It makes the lifecycle gauges and, when KV routing is on, the KV publishers.
- It builds the model card from the `Description` (`build_local_model`), makes
  the admission gate, and attaches the model to the endpoint.
- It serves the endpoint with the call wrapper behind the admission gate.
- It registers the canary of the operator if `WorkerConfig::health_check_payload`
  or `DYN_HEALTH_CHECK_PAYLOAD` has a JSON object. The payload gets the marker
  `_HEALTH_CHECK` (`HEALTH_CHECK_KEY`).
- It serves the route `update/model_taints` of the runtime system, and the RL
  endpoint when `enable_rl` is set.

Hold: `Worker` follows the readiness signal of the entry. While the value is
false the endpoint is out of discovery, the model card stays and the open
calls continue. An entry that is not ready at the start is withdrawn before
the worker reports ready. A discovery call that fails runs again after 1 s.

The stop sequence, after `SIGTERM` or `SIGINT`:

1. Withdraw the endpoint from discovery.
2. The grace period: `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS`, 5 s by default.
3. A prefill worker waits its drain budget: `DYN_PREFILL_DRAIN_TIMEOUT_S`,
   30 s by default, and at most the graceful shutdown timeout less 5 s.
4. `close` of the connection. The calls token fires first: a call that is
   open ends with an engine-shutdown error.
5. The result is `Ok`.

The loss sequence, after `lost` resolves:

1. Withdraw the endpoint from discovery.
2. Fire the calls token: the open calls end at once.
3. The grace period.
4. `close` of the connection.
5. The result is the error of the loss. The process exits with the code 1,
   and its supervisor starts it again.

A loss that arrives after the stop started does not change the stop sequence.
`close` runs one time on each path. If a sequence is longer than
`DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` and the grace period, the process calls
`std::process::exit(911)`. On Linux its supervisor sees the exit status 143
(911 modulo 256).

### The direct host

`direct::serve_direct_engines(drt, specs, plugin, engine, parameters, options)`
starts one loop for each listed engine and returns. It fails, with no
`connect`, on:

- discovery that is not process-local;
- an empty list of engines, or an engine that is listed two times;
- a plugin that does not list the direct host, or that refuses the parameters;
- a runtime that has a direct dispatch.

The loop for one engine:

| Step | What the host does |
|---|---|
| Connect | `connect` of the plugin, with a limit of 30 s. A shutdown cancels it |
| Check | The accept checks. A connection that the host rejects is closed |
| Register | The call wrapper of the entry in `DirectDispatch`, then its endpoint record and its model card in discovery, then one capability report for each entry |
| Serve | The host follows the readiness of the entry and the loss of the connection |
| Hold | While the entry is not ready, its endpoint record is out of discovery. The model card and the dispatch entry stay, so the open calls continue. A discovery call that fails runs again after 1 s |
| Loss | The records and the dispatch entry go. The open calls end with an engine-shutdown error. `close` runs one time |
| Wait | `Backoff`, and 1 s again after a connection registers. 30 s after a configuration error or a rejected connection. Then the host connects again |
| Host stop | The entry serves for the drain window of the HTTP service (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`). Then the host does the steps of a loss, and no `connect` |

- The target of each `connect` has the address as the operator listed it, the
  default worker settings with the namespace of the frontend, the instance id
  `instance_id_for_url(url)` (a hash of the address), and no runtime handle.
- `DirectEngineOptions::apply` sets the namespace of the entry to the
  namespace of the frontend. It sets the model path of the frontend when the
  path that the plugin gave does not exist on the host of the frontend.
- The endpoint record is a `TransportType::Direct` worker. `DirectDispatch` is
  the direct dispatch of the runtime: a router hands each request for those
  workers to it, and it calls the call wrapper of the entry in the process.
- `DirectDispatch` takes calls with one request in. `generate_bidirectional`
  gives an invalid-argument error.
- KV events: when KV routing is on, the host writes the ZMQ publishers of the
  entry into the runtime data of its model card, and the router of the
  frontend subscribes to them. A loopback address of a publisher becomes the
  host of the engine address when that host is not this host.

## Roles

`DisaggregationMode` (`disagg.rs`) is the role of an entry:
`description.worker.disaggregation_mode`. `CommonArgs` (`args.rs`) has the
flag `--disaggregation-mode` (environment variable `DYN_DISAGGREGATION_MODE`).

What a host registers for the role (`resolve_model_type`,
`resolve_worker_type_and_needs` in `worker.rs`):

| Role | Model type | Worker type | Needs |
|---|---|---|---|
| `Aggregated` | The parsed `endpoint_types` | `Aggregated` | None, or `Encode` with `route_to_encoder` |
| `Prefill` | `ModelType::Prefill`, whatever `endpoint_types` says | `Prefill` | `Decode`, and `Encode` with `route_to_encoder` |
| `Decode` | The parsed `endpoint_types` | `Decode` | `Prefill` |
| `Encode` | `ModelType::empty()` | `Encode` | `Prefill` and `Decode`, or `Aggregated` |

- `route_to_encoder` on a decode or an encode entry is an invalid argument.
- An encode entry has no local KV indexer
  (`WorkerConfig::effective_enable_local_indexer`).
- A prefill entry with `TokenDescription::bootstrap_host` and `bootstrap_port`
  publishes them as the disaggregated endpoint of the model card.
- The direct host registers an entry under
  `role.registration_component(worker.component)`: an aggregated entry keeps
  its component, and each other role has a fixed one (`prefill`, `backend`,
  `encode`). The sidecar `Worker` registers under
  `description.worker.component` as it is. A plugin that sets the role also
  sets the component, as the SGLang plugin does
  (`lib/backends/sglang/src/engine.rs`).

`PrefillResult` and `BootstrapInfo` are re-exported from the crate root, so a
plugin crate needs no dependency on `dynamo-frontend-protocols` to read them.

## Design constraints

- **No duplicate logic in plugins.** Before you write logic in a plugin, check
  if a different plugin or a host has it. If it does, move it into `host/`,
  the call wrapper, or a shared module of this crate.
- **One serving trait.** `Serving<P>` is the one serving trait. The payload
  sets the types of a call. It does not set how many items a stream has.
- **Object-safe traits.** `Arc<dyn EnginePlugin>`, `Box<dyn EngineConnection>`
  and `Arc<dyn Serving<Tokens>>` must work. Each method takes `&self`. A
  constructor is in the plugin crate, not on a trait.
- **Hosts are not generic.** `Worker`, `EngineAdapter`, the runner and the
  direct host hold trait objects.
- **The host owns the loop.** No plugin code connects again, waits between two
  `connect` calls, or registers a model.
- **Reuse `DynamoError`.** A method of the interface returns `DynamoError`. No
  custom error type is on a path that reaches a request.

## Test support (`testing.rs`)

The module is behind the cargo feature `testing`:

```toml
[dev-dependencies]
dynamo-backend-common = { workspace = true, features = ["testing"] }
```

### The conformance suite

```rust
#[tokio::test]
async fn my_plugin_satisfies_the_contract() {
    let target = EngineTarget::new(engine_url, HostKind::Sidecar, WorkerConfig::default());
    run_plugin_conformance(&MyPlugin::default(), &target, ConformanceMode::Token)
        .await
        .expect("conformance");
}
```

`run_plugin_conformance(plugin, target, mode)` plays the host. It uses
`accept_plugin`, `connect_with_limit` and `accept` of `host/`. It checks, in
this order:

1. `validate` takes the parameters of the target, and `connect` gives a
   connection that a host accepts, with one tokens entry whose model id is not
   empty and whose KV event sources have different data-parallel ranks.
2. One call gives a well-formed stream. For `ConformanceMode::Token` it is not
   empty, it has no error, exactly one last chunk is its last item, and the
   usage of the last chunk, if it has one, counts the tokens of the stream.
   For `ConformanceMode::Encode` it is one `Stop` chunk with an encoder result
   and no tokens. Each request of the encode mode has one image, under the key
   `image_url`.
3. Eight calls at the same time all end.
4. A call that is cancelled ends in 2 s with a `Cancelled` last chunk. The
   suite runs the abort of the call, as a host does.
5. `lost` did not resolve.
6. `close` ends in its time limit, two times.
7. A second `connect` gives the same data-parallel ranks, and `close` ends two
   times on that connection, which served no call.

A failure is a `ConformanceFailure`. Its variants name the check, for example
`ParametersRefused`, `ConnectFailed`, `ConnectionRejected`, `EmptyModel`,
`ChunkAfterTerminal`, `CancellationNotObserved`, `CancellationIgnored`,
`LostWhileServing`, `KvEventRanksChanged` and `CloseNotEnded`.

### More test support

| Name | What it does |
|---|---|
| `token_call(serving, request, context)` | One token call on a serving object, with no host: it splits the request, copies the probe mark into the context and keeps the abort slot. It gives a `TokenCall` (`stream`, `abort()`) |
| `token_call_with_context(serving, request, ctx)` | The same, with a `CallContext` that the test made |
| `tokens_serving(&entry)` | The serving object of a tokens entry. It panics for a different payload |
| `mock_context()` | A context for one call that is not cancelled |
| `FakePlugin` | A plugin whose engine is a script: it can fail or hang `connect`, lose the connection, hang `close`, script the stream of a call, refuse, stall or hold calls, and ignore a cancel. It counts the connects, the closes and the aborts |
| `FakeEntry` | An entry of the fake plugin: `tokens()`, `frames()`, `json()`, `describe(..)`, `with_readiness(..)`, `with_zmq_kv_events(..)`, `with_pushed_kv_events(..)` |
| `fake_plugin_by_address` | One plugin made of one fake plugin for each address: `connect` goes to the fake plugin of the first address of the target |

The feature `testing` also turns on test-only handles:
`FirstTokenSource::from_publisher`, `DirectDispatch::stopped`,
`direct::serve_direct_engines_with_shutdown_drain` and
`KvStateAgentStatusCell::snapshot`.

### Where the tests are

| Tests | What they cover |
|---|---|
| `tests/connection_toy_plugin.rs` | A whole plugin that uses only public names, and tests that play the host |
| `src/host/*.rs` | The time limits, the accept checks, `HostedConnection`, the capability report |
| `src/adapter.rs` | The call wrapper: cancel and abort, the calls token, the span |
| `src/worker.rs` | The sidecar host for one entry: the model card, the stop and loss sequences, the hold |
| `src/direct.rs`, `lib/frontend/llm/tests/direct_engines.rs` | The direct host, with the fake plugin |
| `src/testing.rs` | The conformance suite against the fake plugin |
| `lib/sidecar/common/src/run.rs` | The runner of the sidecar host |
| `lib/sidecar/testkit/tests/` | The SGLang plugin and the SGLang sidecar against a fake SGLang server, and the fake-plugin sidecar |

## Logging

Keep the log messages of the plugins and of the hosts consistent. When you add
or change a message for an event of the life of a connection, check the other
host and the other plugins.

- `tracing::info!` for an event of the life of the host: `Serving {model} on
  {namespace}.{component}.{endpoint}`, `capability report`, `Engine connection
  closed`, `serving engine directly`.
- `tracing::debug!` for an event of one request: an abort, a cancel.
- `tracing::warn!` for a problem that the host recovers from: `Engine connect
  failed; the sidecar connects again after the wait`, `engine is not serving
  yet`.
- `tracing::error!` for a failure that the host does not recover from: `Engine
  lost; shutting down the worker`, `The sidecar host rejects the engine
  connection`.

## Tracing / OpenTelemetry

The call wrapper opens the span `engine.generate` (target `request_span`) for
each call. On the sidecar host it is a child of the `handle_payload` span of
the runtime (`lib/runtime/src/pipeline/network/ingress/`).

The attributes of the span are `model`, `input_tokens`, `disagg_role`,
`migration_trace_id`, `migration_span_id`, `ttft_ms`, `output_tokens`,
`finish_reason`, `cancelled`, `error_kind`, `avg_itl_ms`, `itl_p50_ms`,
`itl_p99_ms` and `itl_max_ms`. The call wrapper records the values of the
stream out (`ttft_ms`, `output_tokens`, `finish_reason`, `cancelled`, the
`itl` values, and `error_kind` of an `Err` item) only when an OTLP span
exporter is installed (`OTEL_TRACES_EXPORTER=otlp`, or `OTEL_EXPORT_ENABLED=1`
when that is not set; see `lib/runtime/src/logging.rs`).

One case does not depend on the exporter (`StreamSpanFinalizer` in
`adapter.rs`). A stream out that is dropped before its last item, or that ends
with no last item, gets `cancelled = true`, `finish_reason = Dropped` and the
error status `stream dropped before terminal`. `Dropped` is not a
`FinishReason` of an engine.

A plugin uses `tracing` for a span with a name that is known at compile time.
A span that the plugin makes while `call` runs is a child of
`engine.generate`. For a name that is made at run time, use
`dynamo_backend_common::telemetry::start_span(name)`. It opens an
OpenTelemetry span under the current `tracing` span, and the `SpanGuard` that
it returns closes the span on drop.

- Use `.instrument(span)` on a future. Do not hold the guard of
  `span.entered()` across an `.await`. The host polls the stream out after
  `call` returns, outside the future that it runs inside `engine.generate`.
- `tokio::spawn(fut.in_current_span())` keeps the span. A bare `tokio::spawn`
  does not.
- For a call out that must carry the trace context, use
  `dynamo_runtime::logging::inject_trace_headers_into_map(..)` or
  `get_distributed_tracing_context()`.

## Commands

```bash
cargo test -p dynamo-backend-common                         # the unit tests, the toy plugin, the doc tests
cargo test -p dynamo-backend-common --lib host::            # the time limits, the accept checks, the report
cargo test -p dynamo-backend-common --lib plugins           # the registry
cargo test -p dynamo-backend-common --test connection_toy_plugin
cargo test -p dynamo-backend-common --lib --features integration --no-run   # build the integration tests
cargo test -p dynamo-mocker-backend                         # the mocker example and its conformance test
cargo test -p dynamo-sidecar-common --lib                   # the runner of the sidecar host
cargo test -p dynamo-llm --test direct_engines              # the direct host in the frontend crate
cargo test -p dynamo-sglang-sidecar -p dynamo-sidecar-testkit   # the SGLang plugin and sidecar, fake engine
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p dynamo-backend-common
```

## Not built on this branch

The hosts of this branch do less than the design
([`../DESIGN.md`](../DESIGN.md)). The accept checks and the capability report
say so with these words.

| Part of the interface | What the host does | Words of the host |
|---|---|---|
| An entry with the frames payload or the JSON payload | The entry is off. `Worker::new` and the direct host take the tokens payload only | Rows `frames_payload` and `json_payload`: `off: not built on this branch`. The entry: `off: the frames payload is not built on this branch`, `off: the JSON payload is not built on this branch` |
| A tokens entry that does not declare one item in and many items out | The entry is off | `accept::NO_SHAPE_OF_THE_HOST`: `the entry does not declare one item in and many items out; other shapes are not built on this branch` |
| An entry that also declares many items in | The call wrapper sends one item in | Warning: `many items in: not built on this branch` |
| More than one entry that is on | `accept` rejects the connection | `accept::MORE_THAN_ONE_ENTRY`: `more than one entry for each engine is not built on this branch` |
| A connection with no entries | `accept` rejects the connection | `accept::NO_ENTRIES`: `a connection with no entries is not built on this branch`. Row `no_entries`: `off: not built on this branch` (sidecar host), `off: the direct host rejects a connection with no entries` (direct host) |
| `Entry::load` | The host does not read it | Row `load`: `off: not built on this branch` when the entry has a load source |
| `Entry::controls` | The host does not read it, and serves no route for a control | Row `controls`: `off: not built on this branch` when the entry has controls |
| `Entry::canary` | The host does not send it | Row `canary`: `off: not built on this branch` when the entry has a canary and the canary of the operator does not run |
| `Entry::loras` | The host does not read it | Row `lora_cards`: `off: not built on this branch` when the entry has a LoRA list. Row `lora_load_stock_vllm`: `off: not built on this branch` |
| `KvEventSource::Push` on the direct host | `accept` rejects the connection when KV routing is on | `accept::PUSHED_KV_EVENTS_ON_THE_DIRECT_HOST`: `KV events that the plugin pushes are not built on the direct host on this branch` |
| A hold on the direct host | The host follows the readiness signal | Warning: `a held entry has no wake route on this branch` |
| A call of a session that is bound to the replica, while the entry is on hold | The design sends this call to the entry on hold. The host takes the endpoint record out of discovery while the entry is on hold, so the router places no call on the entry, also not a call of a bound session | The accept checks and the capability report have no words for it |
| `Description::routing_policy` | The host does not read it | The accept checks and the capability report have no words for it |
| The engines file of the direct host | The frontend reads no engines file. It takes one engine type (`--direct-backend`) and one address for each engine (`--engine-url`), and gives the plugin no parameters | The accept checks and the capability report have no words for it |

## Key files

| File | What it does |
|------|-------------|
| `connection/plugin.rs` | `EnginePlugin`, `EngineTarget`, `HostKind`, `DEFAULT_CONNECT_TIMEOUT` |
| `connection/connection.rs` | `EngineConnection`, `EntryList` |
| `connection/entry.rs` | `Entry`, `EntryServing`, `Description`, `TokenDescription`, `Shapes`, `ReleaseRule`, `Canary`, `KvEventSource`, `LoadSource`, `Controls`, `HEALTH_CHECK_KEY` |
| `connection/payload.rs` | `Tokens`, `Frames`, `Json`, `TokenHead`, `TokenInput` and the frame types |
| `connection/serving.rs` | `Payload`, `Serving`, `CallContext`, `AbortSlot`, `ItemStream`, `ReplyStream` |
| `plugins.rs`, `plugins/resolve.rs` | The registry and its errors; the resolution of an engine type for a host. Layout and rules: [`../plugins/AGENTS.md`](../plugins/AGENTS.md) |
| `host/limits.rs`, `host/accept.rs`, `host/hosted.rs`, `host/report.rs` | The time limits, the accept checks, `HostedConnection`, the capability report |
| `worker.rs` | `Worker`: registers the model, serves the endpoint, follows the readiness, and runs the stop and loss sequences. `WorkerConfig`, `RuntimeConfig` |
| `direct.rs` | The direct host |
| `adapter.rs` | `EngineAdapter`, `JsonProbeAdapter` |
| `engine.rs` | `chunk::token`, `LLMEngineOutputExt`, `usage()`, and the re-exports of `PreprocessedRequest`, `LLMEngineOutput`, `FinishReason`, `PrefillResult`, `BootstrapInfo` |
| `metrics.rs` | `EngineMetrics` (the metrics handle of the sidecar host for one entry) and `LifecycleGauges`. Private |
| `publisher.rs` | `setup_publishers`: makes the `KvEventPublisher`s of the entry. `Worker` owns them until it stops. Private |
| `structural_tag.rs` | `StructuralTagFlag` (the `--dyn-structural-tag` value), its parser, and `resolve_structural_tag` |
| `args.rs` | `CommonArgs`, the worker flags of a backend binary. `SidecarArgs` of `dynamo-sidecar-common` has it |
| `disagg.rs` | `DisaggregationMode` (`Aggregated`, `Prefill`, `Decode`, `Encode`) |
| `error.rs` | The re-exports of `DynamoError`, `ErrorType`, `BackendError`, and the constructors |
| `transport.rs`, `transport/` | `GrpcEndpoint`, `HttpEndpoint`, `GrpcTransportConfig` (the parameters of a plugin deserialize it too, with durations in whole seconds), `GrpcChannelPool`, `lazy_channel`, `startup_deadline`, the gRPC status mapping, `json_to_struct`, `struct_to_json` |
| `validate.rs` | The stream validator of debug builds |
| `testing.rs` | The test support, behind the feature `testing` |
