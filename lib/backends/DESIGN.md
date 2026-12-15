# Custom engines in Dynamo: the engine connection interface

**Status:** proposal, 15 December 2026. Nothing in this document is implemented. It gives a target
design. It does not describe the code on `main`. [Section 11](#11-status-and-open-points) lists
what was checked in the source and what is open.

## 1. Goals

Dynamo must serve an engine that it does not know, with each Dynamo function that the engine can
support. Today an engine author chooses between three engine traits, two hosts and more than one
build shape. This design gives the hosts one interface. The sidecar integrations of today stay
supported through it.

- **One interface.** One contract between Dynamo and an engine. It is the same for each engine type
  and for each host.
- **All functions.** A custom engine gets each Dynamo function that its capabilities permit:
  KV-aware routing, the prefill and decode split, migration, cancellation, load and health.
- **Three types of engine.** An engine with no serving layer, an engine with an OpenAI-compatible
  serving layer, and an engine with a native serving layer. An engine can support only a part of
  the capabilities.
- **A direct request path.** A request goes from the frontend to the engine service. No sidecar is
  in the request path. The sidecars of today stay as a second host of the same interface
  ([section 10.1](#101-how-the-sidecars-of-today-connect)).
- **The sidecar integrations of today stay.** Each sidecar that Dynamo has today keeps its
  deployment and its engine crate. One bridge presents the engine traits of today as a connection
  ([section 10.2](#102-the-sidecar-integrations-of-today-stay-supported)).
- **Each stream shape, for each payload.** One in and one out, one in and many out, many in and
  many out, through the same interface. No payload fixes the shape.
- **More than one interface for one replica.** One engine can serve a token API and its own routes.
- **Integration points with a version.** Each integration point is documented and has a version.

Not in this design:

- A change to an upstream engine server such as vLLM or SGLang. A function that the API of a stock
  server cannot give is off for that engine.
- The planner in direct mode.
- Authentication and TLS between the frontend and an engine.
- An engine that runs in a Dynamo process. The engine is always a separate service.

## 2. The design in short

> The engine is a service. A plugin connects to it. The connection lists entries. Each entry serves
> one model through one call.

| Idea | Meaning |
|---|---|
| Connect | A plugin has one method, `connect`. The host calls it again after each loss. So a reconnect is the usual path, not a special case. |
| Entries | A connection lists what the engine serves. An entry is one model on one payload. One engine can have many entries. |
| One call | Each entry serves through one method, `call`. A head and a stream go in. A head and a stream come out. |
| Three payloads | Tokens: Dynamo reads the IDs and gives all its functions. Frames: Dynamo forwards the call and does not read it. JSON: a typed endpoint reads the values, for example for a tensor model. |
| Each shape | A payload sets what an item is. It does not set how many items go in or out. Each payload can have one item or many, in and out. |
| One router | Each call goes through the router. The policy of the router follows the payload. |
| Two hosts | The frontend in direct mode, or a sidecar process beside the engine. The plugin is the same. |

## 3. High-level architecture

The request path has three parts: the client, the Dynamo frontend and the engine service. No sidecar
is in the path. The plugin is code in the frontend process. It is the client of one engine.

This is the direct host. A sidecar of today uses the same plugin on the sidecar host: see
[section 10.1](#101-how-the-sidecars-of-today-connect).

![High-level architecture. The Dynamo frontend holds the HTTP service, the token pipeline, the relay, the router and the host loop. Each request goes through the router: a token request after the token pipeline, a frame request after the relay. A plugin gives one connection for each engine. The connection lists entries with a tokens payload or a frames payload. The engine is a separate service.](design/architecture.svg)

*Figure 1. The architecture. Green borders mark the token path. Dashed lines are state and KV events. The lane at the top of the frontend is the path of a frame request. It does not use the token pipeline, but it uses the same router.*

1. **Engine service.** The engine is a separate service. Dynamo is its client. No engine runs in a Dynamo process.
2. **Plugin.** A plugin has one method, connect. It reads what the engine serves. It returns one connection for one engine.
3. **Entries.** The connection lists entries. An entry is one model on one payload. The figure shows two payloads: tokens that Dynamo reads, and frames that Dynamo forwards. The third payload, JSON, is in Figure 2.
4. **Host loop.** The host connects, registers the entries and follows their state. After a loss it withdraws them and connects again. The contract is the same on the two hosts.
5. **Token request.** Dynamo owns the API, the chat template and the tokenizer. The router selects a replica with the token IDs. The entry sends them. KV events go back to the router.
6. **Frame request.** The relay makes the call head and does not read the body. The same router selects a replica: by load, or by session affinity. One call is one HTTP exchange or one WebSocket session.

### 3.1 Units and owners

| Unit | Owner | Interface | Job |
|---|---|---|---|
| HTTP service | Dynamo | The routes of the client | It finds the model and the entry for each request. |
| Token pipeline | Dynamo | The `tokens` payload | Chat template, tokenizer, parsers. It makes the token request and the text of the reply. |
| Typed handler | Dynamo | The `frames` payload | For chat and completions of an OpenAI-compatible server. It checks the request, forwards the JSON of the client as a frame call, and reads the reply for usage. |
| Relay | Dynamo | The `frames` payload | It makes the call head and forwards the frames. It does not read a body, and it does not select a replica. |
| Router | Dynamo | Each payload | It selects the replica for each call and passes over a replica after a failed call. Tokens: KV-aware routing, the prefill and decode split, migration. Frames: the fewest calls in flight, and session affinity. JSON: the router mode of the frontend, as today. |
| Host loop | Dynamo | `connect`, `entries`, `lost`, `close` | It connects, registers, holds, withdraws and connects again. The contract is the same on the two hosts. |
| Plugin | Dynamo repository, one for each engine type | `connect` | It speaks the protocol of the engine. It has no reconnect code. |
| Connection | The plugin | `entries`, `lost`, `close` | One life of one connection to one engine. |
| Entry | The plugin | Description, serving, readiness, optional parts | One model on one payload, with its own model card. |
| OpenEngine backend SDK | The OpenEngine repository | OpenEngine | The server of an engine with no service. It runs in the process of the engine. |
| Engine service | The engine team | OpenEngine, an OpenAI-compatible API, or a native API | The model and inference. It owns its state. |

The two hosts are the frontend in direct mode (the direct host) and the sidecar worker (the sidecar
host).

### 3.2 One router for each payload

Each call goes through the router. The token pipeline, the typed handlers and the relay prepare a
call. They do not select a replica.

- **Tokens.** The router reads the token IDs. So it can use KV-aware routing, the prefill and decode
  split, and migration.
- **Frames.** The router does not read the body. It selects the replica with the fewest calls in
  flight. A route that keeps state on one replica uses session affinity.
- **JSON.** The router uses the mode of the frontend, as today.
- **Each payload.** The router follows the readiness of each entry, passes over a replica after a
  failed call, and counts the calls in flight. This logic is written one time.

The router type of today is generic over the request type. It has a path for one item in and a path
for a stream in, and it calls the engine through a final step that the host supplies. The WebSocket
sessions of today (realtime, actions) use it. The path for a stream in selects by round robin, at
random or by the least load.

Session affinity is not in this generic router. It is in the routing host of token requests. So the
binding table of a frame call is new work.

### 3.3 The router path of a frame call

A frame call uses the same router type as a token call. The rules below are a proposal. The rules
for session affinity and for the pass-over come from the earlier revisions of this design, where
reviews read them against the source in an older form of the interface.

- **The path.** A frame call uses the path of the router for a stream in. The head is the first item
  of the stream in, and the reply head is the first item of the stream out. So the final step of the
  router does not change.
- **Selection.** The replica with the fewest calls in flight. The path for a stream in has this mode
  today. Each frontend counts its own calls.
- **A policy for each entry.** The description of an entry carries its routing policy. The model
  card has a place for it today: the router configuration of a card. So one frontend can serve a
  token entry with KV-aware routing and a frames entry with the fewest calls.
- **Candidates.** The candidates of a call are the ready entries that declare the operation and that
  serve the model of the call. A route with the model rule `none` takes each ready entry that
  declares the operation.
- **A key for each entry.** The key of the direct dispatch is the instance id of the engine with the
  endpoint name of the entry. So two entries of one engine have different keys.
- **A replica that fails.** The router selects one time, before the first frame. It does not send a
  frame call again. After a failed call it passes over the replica for a short time, so the next
  calls go to a different replica. The rules of a call give the times.

Session affinity:

- **The header.** The client sends a session id in the header `x-dynamo-session-id`. The first call
  of a session binds it to the replica that the router selects. A later call with the same id goes
  to that replica.
- **The table.** The frame path has its own binding table, one for each frontend. It is built on the
  session-affinity crate (`lib/router/session-affinity`). It does not use the coordinator of today,
  which is a part of the routing host of token requests.
- **What a binding names.** The registration number of the replica. The number is new after each
  withdraw. So a session does not follow a replica that started again with no state.
- **Hold.** An entry on hold still gets the calls of its bound sessions. A client must be able to
  read a job from a replica that drains.
- **Loss.** If the bound replica was withdrawn, the call fails one time with an error that says so.
  The next call of the session binds again.
- **No header.** The router selects as for a call with no binding, and a later call can reach a
  different replica. The capability report has a warning for an entry with a stateful operation.
- **Several frontends.** The bindings are for each frontend. A deployment with stateful operations
  runs one frontend, or it puts a load balancer that is sticky on the session header before the
  frontends. The sync of bindings between frontends is planned work (ai-dynamo/dynamo issue 18792).
- **No silent move.** A bound session is not passed over, and it does not move to a different
  replica without an error.

## 4. The units and their interfaces

The interface has three units: the plugin, the connection and the entry. Each entry has one serving
object. The names in the code are working names.

![The units of the interface. The host calls connect of the plugin. The plugin returns a connection with the methods entries, lost and close. Each entry has a description, a readiness signal, optional parts, and one serving object with one method, call. The payload is tokens, frames or JSON.](design/units.svg)

*Figure 2. The units. The plugin, the connection and the entry are the same for each engine type. Only the payload of the call is different.*

1. **connect.** The host calls connect with the target: the engine, its settings and a time limit. The plugin returns a whole connection or an error. Nothing half-built crosses the interface.
2. **Connection.** entries gives what the engine serves. lost resolves when that description can be stale. close closes the client. It does not stop the engine.
3. **Entry.** The description is the data for the model card. Readiness is a watch of one boolean. False is a hold: no new work, and open calls continue.
4. **Serving.** Each entry has one serving object with one method, call. A head and a stream go in. A head and a stream come out.
5. **Payload.** The payload sets what an item is. Tokens: Dynamo reads the IDs and gives all its functions. Frames: Dynamo forwards them and does not read them. JSON: a typed endpoint reads the values, for example for a tensor model. Each payload can have one item or many, in and out.
6. **Optional parts.** An engine gives only what it has: KV event sources, load, controls, a canary, a list of LoRA adapters. They are data on the entry. So the capability report needs no more calls.

```rust
// The plugin. One object for each engine type. It lives as long as the host.
trait EnginePlugin {
    async fn connect(&self, target: &EngineTarget)
        -> Result<Box<dyn EngineConnection>, DynamoError>;
}
// EngineTarget: the addresses of one engine, the settings of its group,
// the host kind, the instance id and the time limit.

// One connection to one engine.
trait EngineConnection {
    fn entries(&self) -> Vec<Entry>;        // what the engine serves; can be empty
    async fn lost(&self) -> DynamoError;    // resolves: withdraw, then connect again
    async fn close(&self);                  // closes the client; never stops the engine
}

// One model on one payload.
struct Entry {
    description: Description,                   // the data of the model card
    serving: EntryServing,                      // the serving object
    readiness: Option<watch::Receiver<bool>>,   // false: hold
    loras: Option<watch::Receiver<Vec<LoraAdapter>>>,  // one card for each
    kv_events: Vec<KvEventSource>,              // optional parts:
    load: Option<LoadSource>,                   //   an engine gives
    controls: Option<Controls>,                 //   only what it has
    canary: Option<Canary>,
}

// One serving trait. The payload P sets the four types.
// It does not set the shape: each stream has one item or many.
trait Serving<P: Payload> {
    async fn call(&self, head: P::Head, input: Stream<P::In>, ctx: CallContext)
        -> Result<(P::ReplyHead, Stream<P::Out>), DynamoError>;
}

// The serving object of an entry: one of the three payloads.
enum EntryServing {
    Tokens(Arc<dyn Serving<Tokens>>),   // Dynamo reads the token IDs
    Frames(Arc<dyn Serving<Frames>>),   // Dynamo forwards HTTP or WebSocket frames
    Json(Arc<dyn Serving<Json>>),       // JSON values; a typed endpoint reads them
}
```

### 4.1 Rules of each interface

| Interface | Called by | Rules |
|---|---|---|
| `connect(target)` | The host, each time it has no connection | It returns a whole connection or an error. An error is normal while the engine starts. It ends at the time limit of the target at the latest. The plugin object lives as long as the host. So it can keep state between two connections. |
| `entries()` | The host, after `connect` | The list is for the life of the connection. It can be empty, for a follower node. Two entries of one connection have different endpoint names. |
| `lost()` | The host, while it serves | It resolves one time: when the connection ends, or when what `connect` reported can be stale. It is for the whole engine. |
| `close()` | The host: after a loss, and when the host stops | It closes the client. A call that is open ends. It does not stop the engine. It obeys a time limit. |
| `readiness` of an entry | The host follows the watch | False is a hold: no new work, open calls continue, the card stays. No signal means always ready. |
| `loras` of an entry | The host follows the watch | The LoRA adapters that the engine has now. The host publishes one model card for each adapter, under the entry. A change of the list stops no call. |
| `Serving::call` | The router, after it selects the entry of the request | A head and a stream in, a head and a stream out. A cancel is the context of the call. No reply changes the state of an entry. The rules of a call have their own table. |
| Optional parts of an entry | The router, the metrics, the control routes | KV event sources, load, controls, canary. An absent part turns its function off, and the report says so. |

### 4.2 One serving trait, three payloads

A separate trait for each kind of engine is not necessary. The shape of a call is the same for each
engine: a head and a stream go in, a head and a stream come out. So one trait is sufficient.

The payload is not the same. Dynamo must read token IDs for KV-aware routing, for the prefill and
decode split, and for migration. If tokens went as frames, Dynamo would parse each chunk again, and the
compiler could not check the types. Thus the trait has a payload parameter, and the tokens stay
typed.

- **Tokens.** Typed items that Dynamo reads. Dynamo routes on the token IDs and gives all its
  functions.
- **Frames.** Items that Dynamo does not read. It forwards HTTP or WebSocket frames. The JSON body
  of an HTTP request is one frame.
- **JSON.** JSON values that a typed endpoint of the frontend reads, for example for a tensor model
  behind Triton. The router does not read them.

**A payload does not set the shape.** A payload says what one item is, and how much of it Dynamo
reads. It does not say how many items go in or come out. Each payload can have one item or many, in
each direction. The section on streams has the shapes.

The frontend prepares the payloads in separate units: the token pipeline, the typed handlers and the
relay. Then the paths meet at one router. The reason for separate units is the work of Dynamo, not
the interface: Dynamo does more work on a payload that it can read.

| Payload | Head in | One item in | Head out | One item out | What Dynamo reads |
|---|---|---|---|---|---|
| **Tokens** | The values that are fixed for the call: the model, the sampling values, the stop rules, the routing hints | A token input: token IDs, with their media references | None | A token chunk: IDs, finish reason, usage | All of it. The router uses the token IDs of the first item in |
| **Frames** | Verb, path, query, headers, model name | A frame: text, binary or close | Status, headers, subprotocol | A frame: text, binary or close | The head, the reply head and the close. Not the body |
| **JSON** | The model name | A JSON value, as the frontend forwards it | None | A JSON value | A typed endpoint of the frontend reads the values. The router does not |

### 4.3 The types of the interface

Each type gets its content from the code of today. The last column gives the source.

| Type | Content | In the code of today |
|---|---|---|
| `EngineTarget` | The addresses of one engine: one address, or a list for an engine with more than one listener. The settings of the group and of the member. The worker settings: the role, `route_to_encoder`, the parsers, the chat template. The host kind. The instance id. The time limit of `connect`. On the sidecar host, a handle of the runtime. | `EngineTarget`, `WorkerConfig` |
| `Description` | For each payload: the model id, the served name and the aliases; the endpoint name and the endpoint types; the role (aggregated, prefill, decode or encode); the routing policy, if the entry needs one; if the entry takes release requests while it is on hold; the shapes of the entry: one item in or many, one item out or many. Tokens: the model input, the context length, the KV block size and count, the limits of the engine, the range of data-parallel ranks, the bootstrap address of a prefill and decode pair, the runtime data. Frames: the operations (route, model rule, stateful) and the names of the forwarded headers. JSON: the tensor model configuration. | `EngineConfig`, `LlmRegistration`, the model fields of `WorkerConfig`, `tensor_model_config`, `is_cleanup_request` |
| `LoraAdapter` | The name of a LoRA adapter and the data of its model card. | The LoRA cards that the vLLM crate publishes |
| `Controls` | A list of control names and a list of update names. `validate(name, body)`, which does not change the engine. `apply(name, body)`. The host owns the order: before a pause, a sleep or a memory release it holds each entry of the engine; after a resume or a wake it ends the hold when the reply says that the engine serves. | `supported_controls`, `validate_engine_control`, `engine_control`, `supported_updates`, `engine_update` |
| `LoadSource` | A stream of load values for each rank, which the plugin pushes. It can also give the metrics text of the engine. With no load source the host counts the calls in flight. | `setup_metrics` and its publisher |
| `Canary` | The head and the body of one call. The host sends it through `call`, with a probe mark in the context, when the entry has no traffic. | `health_check_payload` |
| `KvEventSource` | A ZMQ address for each rank, on the two hosts. Or a stream that the plugin pushes, on the sidecar host only. | The same type |
| `CallContext` | The request id, the cancel signal, the trace context, the signal for the first token and the probe mark. | `GenerateContext` |

### 4.4 The rules of a call

The table gives what the host does for each event of a call, and what the client gets.

| Event | What the host does | Tokens | Frames and JSON |
|---|---|---|---|
| `call` gives an error before the first item, and the error says that the engine did not take the call: cannot connect, disconnected, a timeout, engine shutdown, or no type | The router passes over the replica for the inhibition time of the runtime (5 s by default) | The frontend sends the request to a different replica | The client gets the error: 503 for an HTTP call. The call is not sent again |
| An overload error. For a frame call also a reply head with the status 429 or 503 | The router passes over the replica for the overload time of the runtime | The client gets the error. The request does not migrate | The client gets the error or the reply |
| For a frame call: a reply head with a different 5xx status, but for 501 | The router passes over the replica for the inhibition time | Not applicable | The client gets the reply |
| The stream out ends with an error after the first item: engine shutdown, disconnected, or a stream with no last item | The router passes over the replica for the inhibition time | The frontend migrates the request. A different replica continues after the tokens that the client has | The call ends. A WebSocket client gets the close code 1012. An HTTP reply that has started ends with an error |
| An invalid-argument error. Each other reply of a frame call | Nothing | The client gets the error | The client gets the error or the reply |
| The client drops, or it cancels | The host cancels the context of the call. The plugin tells the engine; for OpenEngine it sends `Abort`. For an entry with the decode role the host holds the cancel until the first chunk, 5 s at most, so that the KV transfer of the prefill peer does not stay open. The router does not pass over the replica | The stream ends | The plugin closes the call to the engine |
| A close frame with the code 1012 from the engine | The relay reads the close of a frame call. The router passes over the replica for the inhibition time | Not applicable | The client gets the frame |
| Withdraw after a loss | The host removes the cards, so that no new call is selected. Then it calls `close`. Each call that is open ends with an engine-shutdown error, not with a cancel | The open requests migrate | A WebSocket client gets the close code 1012. An HTTP call with no reply head gets 503 |
| The host stops | Direct host: the entries stay in routing for the drain window of the HTTP service. Then the host calls `close`, and the open calls end. Sidecar host: the grace period and the drain of a prefill worker, as today | The open requests can end in the drain window | The open calls can end in the drain window |

- **The call wrapper stays.** Today one wrapper, `EngineAdapter`, wraps each engine. It orders the
  cancel, gives the engine-shutdown error at the end of a connection, makes the trace spans and
  gives the signal for the first token. It is host code, written one time. In this design it wraps
  the serving object of each entry.
- **What Dynamo reads of a frame call.** The head, the reply head and the close. It does not read
  the body of a frame.
- **A pass-over is a preference, not a state.** The entry stays ready and listed. If each ready
  candidate is in a pass-over time, the router selects among them. So a pool of one replica is not
  locked out.
- **Backpressure.** The plugin pulls the stream in. The relay reads from the client only when the
  plugin pulls.
- **A limit.** A WebSocket session that fails after the upgrade is in no row, because its reply head
  is 101. Such a replica is not passed over.

## 5. The loop: connect, serve, connect again

A client of a remote service must expect that the service stops and starts again. So the loop is a
part of the interface. The host owns it. A plugin implements `connect` only.

![The host loop. Connect, register, serve. A readiness of false gives a hold. A loss gives withdraw, close, wait, and connect again. An error of connect also goes to wait. On the sidecar host the wait and the next connect are a restart of the process.](design/host-loop.svg)

*Figure 3. The loop. It is a part of the interface: a plugin implements `connect`, and the host owns each other step. A plugin has no reconnect code.*

1. **Connect.** The host calls connect. An error is normal while the engine starts. Then the host waits and connects again.
2. **Register.** The connection gives the entries. The host makes one model card for each entry. It prints the report: each function, on or off, with the reason.
3. **Serve.** Requests go to the entries. The host follows the readiness of each entry and the loss signal of the connection.
4. **Hold.** Readiness is false: the engine cannot take new work now, but what connect reported is still true. The host stops placement. Open calls continue.
5. **Lost.** The connection ends, or what connect reported can be stale: the engine started again, or its identity changed. The host withdraws all entries of the engine.
6. **Connect again.** The host closes the connection, waits and connects again. Each new connection reads the engine again. So no stale fact stays in Dynamo. On the sidecar host the process stops after a loss, and its restart is the next connect.

Rules:

- **Hold.** The engine cannot take new work now, but what `connect` reported is still true. The
  entry keeps its card. Open calls continue.
- **Loss.** What `connect` reported can be stale. The host withdraws each entry of the engine and
  builds the connection again.
- **Time limits.** `connect` and `close` have a time limit ([section 5.2](#52-time-limits)). The
  host cancels a `connect` when the host stops.
- **No stale facts.** Each connection reads the engine again: its identity, its model, its role and
  its KV sources.
- **Rejected description.** If the host rejects what the engine reports, it prints the reason and
  tries again slowly. A remote engine can change while the frontend runs.
- **Two hosts, one contract.** The frontend in direct mode runs the loop in its process. On the
  sidecar host the loop is the process and its supervisor.

### 5.1 Where the loop runs

The contract is the same on the two hosts: the host calls `connect`, serves the entries, and after a
loss it withdraws them and calls `close`. The place of the loop is different.

| Step | Direct host | Sidecar host |
|---|---|---|
| Where the loop runs | In the frontend process | The process and its supervisor |
| `connect` while the engine starts | An error. The host waits and calls `connect` again | The worker calls `connect` again in its process until the startup deadline. Then it exits |
| After a loss | Withdraw, `close`, wait, `connect` again | Withdraw, `close`, exit with the code 1. The supervisor starts the process again, and that is the next `connect` |
| The instance id | From the URL of the engine. It is the same after each connect and in each frontend | The id of the process. It is new after each restart |
| What the plugin sees | `connect`, then `lost` or `close` | The same |

- A loop in the sidecar process is possible later. It needs state for each connection in the worker.
  Today the lifecycle state, the metrics and the instance id of the worker belong to the process.
- **First state.** The host adds the cards and the control routes of an entry when `connect`
  returns. Placement starts when the readiness is true, or when the entry has no readiness signal.
  So an engine that sleeps at the start of the frontend has a wake route.

### 5.2 Time limits

| Limit | Value | Today |
|---|---|---|
| One `connect` on the direct host | 30 s | The direct host does not limit the factory |
| `connect` on the sidecar host | The startup deadline of the sidecar (`--grpc-startup-deadline-secs`) | The same deadline |
| The wait before the next `connect` | 1 s, then double, to 30 s at most | The same on the direct host |
| The wait after a description that the host rejects | 30 s | The direct host does not try again |
| `close` | 10 s | No limit |
| The hold of a cancel for a decode entry | To the first chunk, 5 s at most | The same |

The values 30 s for one `connect`, 30 s after a rejected description and 10 s for `close` are
proposals.

### 5.3 More than one frontend on one engine

- Each frontend has its own connection to the engine, its own health watch and its own KV
  subscription. N frontends and M engines give N x M connections.
- The instance id of an engine comes from its URL. So it is the same in each frontend.
- The engine owns its state. A control call through one frontend changes the engine. The engine
  changes its readiness, and each other frontend follows that signal. Before the signal arrives, a
  different frontend can send a request to an engine that sleeps. That request fails with a typed
  error.
- Call counts and session bindings are for each frontend. The load that an engine reports is the
  same for each frontend.

## 6. Three integration points

An engine is one of three kinds: an SDK engine, an OpenAI-compatible server, or a native server.
Each kind has one integration point. Each point ends at the same interface in Dynamo: a connection
with a list of entries.

| Kind of engine | The engine has | Integration point | The author writes | Plugin | Payload | What has a version |
|---|---|---|---|---|---|---|
| SDK engine | No service | The OpenEngine backend SDK | One backend class. No Dynamo code | `openengine` | Tokens. Frames for the operations that it declares | The OpenEngine schema revision |
| OpenAI-compatible server | An OpenAI-compatible service | The engines file | Configuration. No code | `openai` | Frames. Chat and completions stay typed at the frontend | The `version` field of the engines file |
| Native server | A native service | The plugin interface | A plugin crate in the Dynamo repository | Its own, for example `vllm`, `sglang`, `tokenspeed` | Tokens, frames or JSON | The Dynamo release |

### 6.1 SDK engine: an engine with no service

The engine has a model and a scheduler, but no server. The author uses the OpenEngine backend SDK.
The SDK serves the OpenEngine contract from the process of the engine.

- The author writes one backend class: a description, `generate` and `abort`.
- Optional: KV events, load, controls, the encoder role, and handlers for its own operations.
- For KV events the SDK has a ZMQ publisher. The engine lists it in `GetKvEventSources`.
- An operation is a route of the engine, for example a WebSocket session. Dynamo serves the route
  to the client. The frames go to the handler through one OpenEngine stream
  ([section 8.1](#81-the-frames-exchange-new)).
- The SDK has one gRPC server. It has no HTTP server.
- Dynamo has one plugin for all such engines, `openengine`. The author writes no Dynamo code.
- The entry has the tokens payload. So the engine gets each Dynamo function that it has the
  capability for.

```python
# Sketch. The SDK API is not final.
class MyBackend(Backend):
    def describe(self):
        # model, role, capabilities
        return Description(model="my-model",
                           role="aggregated",
                           kv_events=True)

    async def generate(self, request):
        # token IDs in, token IDs out
        ids = request.token_ids
        async for out in self.engine.run(ids):
            yield out

    async def abort(self, request_id):
        self.engine.cancel(request_id)

    # Optional: an operation of the engine.
    # Dynamo serves the route to the client.
    @operation("WS /v1/realtime")
    async def realtime(self, head, frames):
        async for frame in frames:
            yield self.engine.step(frame)

serve(MyBackend())   # the SDK owns the server
```

![An SDK engine. An engine with no service uses the OpenEngine backend SDK. The author writes one backend class. The SDK serves OpenEngine over gRPC. The openengine plugin of Dynamo connects and returns a token entry. KV events and load go to the router. The operations of the engine use one OpenEngine exchange of frames, so the SDK has no HTTP server.](design/sdk-engine.svg)

*Figure 4. An SDK engine: an engine with no service. Dashed lines are optional parts.*

1. **What the author writes.** The engine has no server. The author writes one backend class: a description, generate and abort. The author writes no Dynamo code.
2. **The SDK serves.** The SDK owns one gRPC server, the health names, the identity, the checks of each request and the drain. It serves the OpenEngine contract. It has no HTTP server. For KV events it has a ZMQ publisher.
3. **connect.** The openengine plugin reads the server information, the model information and the health. It returns one token entry for each model.
4. **A request.** Dynamo applies the chat template and the tokenizer. The entry calls Generate with token IDs. Token IDs come back as a stream, and Dynamo makes the text.
5. **All functions.** KV events and load go to the router. So the engine gets KV-aware routing, the prefill and decode split, and migration.
6. **Own operations.** The backend can also declare its own routes, for example a WebSocket session. Dynamo serves the route to the client. The entry with the frames payload sends the frames through one OpenEngine stream. The same router selects its replica.

### 6.2 OpenAI-compatible server

The engine has its own HTTP server with OpenAI routes. vLLM-Omni is an example. The server does not
change. The operator adds a group to the engines file.

- Dynamo has one plugin for all such servers, `openai`. Its probe is `GET /v1/models`.
- If the server lists more than one model, `connect` gives an error that lists the names. A setting
  of the group can then name the model.
- The entry has the frames payload. Its operations are the routes of the server.
- Chat and completions stay typed at the frontend. Dynamo checks the request and reads usage from
  the reply.
- Other routes pass through: speech, images, video, realtime.
- A route that keeps state on one replica uses session affinity.

```yaml
# engines file of the frontend
version: 1
groups:
  - name: omni
    type: openai
    members:
      - http://omni-0.omni:8091
      - http://omni-1.omni:8091
    operations:
      add:
        - route: POST /v1/audio/speech
          model: json:model
        - route: GET /v1/videos/{video_id}
          model: none
          stateful: true
```

![An OpenAI-compatible server. An engine with an OpenAI-compatible service needs configuration only. The openai plugin asks for the model list and returns one entry with the frames payload. Chat stays typed at the frontend. Other routes pass through the relay. The router selects the replica for each call.](design/openai-compatible-server.svg)

*Figure 5. An OpenAI-compatible server. The top lane is the path of a route that has no typed handler.*

1. **Configuration only.** The server exists and does not change. The operator adds one group to the engines file: the type openai and the URL. No code is necessary.
2. **connect.** The openai plugin asks GET /v1/models. It expects one model. If the server does not answer, the host waits and connects again.
3. **Entry.** The plugin returns one entry with the frames payload. Its operations come from a default table in the plugin. The engines file can add or remove an operation.
4. **Chat.** Chat and completions stay typed. The handler checks the request and forwards the JSON of the client. It reads the SSE reply for usage and the time to the first token.
5. **Other routes.** Speech, images, video and realtime pass through. The relay forwards the frames. The router selects the replica, by load or by session affinity.
6. **Limits.** The server keeps its tokenizer, so Dynamo does not see token IDs. KV-aware routing, the prefill and decode split and token migration are off. The report says so.

### 6.3 Native server

The engine has a server with its own protocol. vLLM and SGLang have a gRPC token server with KV
events over ZMQ. The server does not change. A plugin crate in the Dynamo repository speaks its
protocol.

- The plugin implements `connect` and the conversion in `call`.
- With the tokens payload the engine gets all Dynamo functions.
- A tensor server such as Triton gives entries with the JSON payload, one for each model.
- A plugin can also give a frames entry and read the frames. The robot-policy plugin does this: it
  reads the frames of a session and speaks gRPC to its scheduler.
- The direction of the connection is a choice of the plugin. For TokenSpeed the frontend binds and
  the engine dials. The plugin object keeps the listener between two connections. `connect` waits
  for the engine in the time limit. Such an engine belongs to one frontend.
- A target can have more than one address, for an engine with more than one listener.
- A follower node of a multi-node engine gives a connection with no entries. Only the sidecar host
  accepts it.
- A native server can also add an OpenEngine endpoint. Then it uses the `openengine` plugin and
  needs no plugin of its own.

```rust
// Sketch of a plugin crate: lib/backends/<engine>
// The method of `impl EnginePlugin for NativePlugin`.
async fn connect(&self, target: &EngineTarget)
    -> Result<Box<dyn EngineConnection>, DynamoError>
{
    // An error is "not serving yet".
    // The host tries again.
    let client = NativeClient::dial(target).await?;
    let info = client.server_info().await?;
    // A fact that the server does not report
    // comes from the settings of the group.
    let role = info.role.or(target.settings.role);
    Ok(Box::new(NativeConnection::new(
        client, info, role)))
}

impl Serving<Tokens> for NativeTokens {
    async fn call(&self, request, _input, ctx) -> ... {
        // Convert the request to the native form.
        // Send token IDs. Convert each native
        // chunk to a token chunk.
    }
}
```

![A native server. An engine with a native service keeps its protocol. A plugin crate in the Dynamo repository speaks that protocol. It returns a token entry, the addresses of the KV events, and the state from the health service of the engine.](design/native-server.svg)

*Figure 6. A native server. The example is a gRPC token server with KV events over ZMQ, as vLLM and SGLang have.*

1. **The server keeps its protocol.** The engine has a native server with its own token protocol. It does not change. No sidecar is in the request path.
2. **A plugin crate.** A plugin crate in the Dynamo repository speaks that protocol. It implements connect and the conversion in call. It is linked into the frontend.
3. **connect.** connect reads what the server reports. A fact that the server does not report comes from the settings of its group in the engines file. An example is the role of a vLLM engine.
4. **A request.** The entry has the tokens payload. So Dynamo keeps the API, the chat template and the tokenizer. The plugin sends token IDs in the native form.
5. **KV events.** The entry lists the ZMQ addresses of the KV events. The router subscribes to them. So this engine gets all functions.
6. **State.** The plugin follows the health service of the engine. Not ready gives a hold. The end of the connection gives a loss, and the host connects again.

### 6.4 Functions for each kind of engine

A function goes with a payload and with a capability, not with an engine name. The frontend prints
one report at setup: each function, on or off, with the reason.

| Dynamo function | SDK engine | OpenAI-compatible server | Native server, tokens |
|---|---|---|---|
| Replica selection, hold, withdraw, connect again | Yes | Yes | Yes |
| Request checks, cancel, traces | Yes | Yes | Yes |
| OpenAI API, chat template, tokenizer and parsers of Dynamo | Yes | No. The server uses its own | Yes |
| KV-aware routing | Yes, with KV events | No | Yes, with KV events |
| Prefill and decode split | Yes, with the prefill and decode roles | No | Yes, with the prefill and decode roles |
| Migration after the first token | Yes | No | Yes |
| Usage and the time to the first token | Yes | In part: for chat and completions | Yes |
| The engine's own routes, HTTP and WebSocket | Yes, through the OpenEngine exchange of frames | Yes | In part: if the plugin gives a frames entry |
| Session affinity for a route that keeps state | Yes, on a frames entry | Yes | In part: on a frames entry |

### 6.5 Versions of the integration points

| Integration point | Version | Rule |
|---|---|---|
| OpenEngine backend SDK: the wire | `schema_revision` and `minimum_client_revision` of OpenEngine | The plugin refuses an engine whose minimum is above the revision of the plugin. The message names the two revisions. |
| OpenEngine backend SDK: the class API | The version of the SDK package | It is separate from the revision of the wire. A new SDK release can keep the wire revision. |
| Engines file | The `version` field of the file | The frontend refuses a file with a version that it does not know. |
| Plugin interface | The Dynamo release | A plugin crate is in the Dynamo repository and is built with its host. Plugins are not linked at run time. |
| Engine traits of today: `LLMEngine`, `RawEngine` and the factory | The Dynamo release | Supported through the bridge, for the crates that use them today. A new engine uses `connect`. |

### 6.6 Functions for each host

A plugin lists the hosts that it supports. The table gives what each host does with an entry.

| Function | Direct host | Sidecar host |
|---|---|---|
| The tokens payload | Yes | Yes |
| The frames payload | Yes | No |
| The JSON payload | Planned: it needs a dispatch for the JSON payload | Yes |
| Connect again after a loss | Yes, in the process | Yes, by a restart of the process |
| Hold from the readiness of an entry | New work. The direct host of today follows the loss signal only | Yes |
| KV events from the ZMQ publishers of the engine | Yes | Yes |
| KV events that the plugin pushes | No | Yes |
| Load and engine metrics | New work. The host adds a label for the replica | Yes |
| Canary | New work | Yes |
| Controls and updates | New work: routes for each replica, `/engine/<id>/control/<name>` and `/engine/<id>/update/<name>` | Yes |
| Model cards for the LoRA adapters of an entry | New work | Yes |
| LoRA load on a stock vLLM server | In part: only with a volume that the frontend and the engine share | Yes |
| Admission gate | Planned (ai-dynamo/dynamo issue 18792) | Yes |
| A connection with no entries (a follower node) | No | Yes |
| Drain when the host stops | Yes: the drain window of the HTTP service | Yes: the grace period, and the drain of a prefill worker |
| State that frontends share: call counts, session bindings | Planned (ai-dynamo/dynamo issue 18792) | Yes |

"All functions on the direct path" is the direction. It is not the state of the code. The cells with
new work are the work of this design. The capability report prints this table for each entry at
setup.

## 7. Streams: many in, many out

The method `call` takes a stream and returns a stream, for each payload. So one method has each
stream shape. A new shape needs no new trait. The payload sets what an item is. The shape sets how
many items go in and come out. The two are independent.

![Three stream shapes through one call. One frame in and one frame out. One frame in and many frames out. Many frames in and many frames out at the same time. The router selects a replica one time for each call.](design/streams.svg)

*Figure 7. Three stream shapes through one method. The top lane is the stream in. The bottom lane is the stream out. The example is a frame call. Each payload has the same shapes.*

1. **One in, one out.** A JSON request is one frame in. Its reply is one frame out. The head has the verb, the path, the headers and the model name.
2. **One in, many out.** An SSE reply or an audio reply is many frames out. The body can be JSON, audio, multipart or bytes. A token request of today has this shape too: one item in, token chunks out.
3. **Many in, many out.** A WebSocket session, for example /v1/realtime, sends frames in the two directions at the same time. The whole session is one call. For an SDK engine it is one OpenEngine stream. A token call or a JSON call can have this shape too.
4. **One replica for a call.** The router selects the replica one time, at the start of the call. A call stays on its replica. A route that needs state from an earlier call uses session affinity: the header x-dynamo-session-id keeps the session on one replica.
5. **The end of a call.** A client that drops cancels the call. When the host withdraws a replica, an open WebSocket session gets the close code 1012.

| Shape | Tokens | Frames | JSON |
|---|---|---|---|
| One in, one out | A request whose reply is one chunk | A JSON request with a JSON reply | A tensor request with one reply |
| One in, many out | A chat or completion request: token chunks out | Chat with SSE, speech audio, a video download | A tensor model that sends its reply in parts |
| Many in, one out | An input that arrives in parts, then one reply | An upload in parts | Tensor values in parts, then one reply |
| Many in, many out | A token session: input and output at the same time | A WebSocket session: `/v1/realtime`, a robot policy | A tensor stream in the two directions |

- **The interface fixes no shape.** `call` has a stream in and a stream out for each payload. One
  item is a stream of one item. No payload has its own rule for the number of items.
- **The entry says what it serves.** The description of an entry has its shapes: one item in or
  many, one item out or many. They are a capability, as each other part of an entry. The router
  selects only among the entries that have the shape of the call.
- **The runtime has each shape today.** Read in the source, not run (`main` at `905cc60`): the
  pipeline types of the runtime are generic over the item. They have one item in or a stream in, and
  one item out or a stream out (`SingleIn`, `ManyIn`, `SingleOut`, `ManyOut`). The router and the
  ingress of the request plane have a dispatch for a stream in. So no shape needs a new transport in
  Dynamo.
- **What has one shape today is not the interface.** The traits of today: `generate` of `LLMEngine`
  and of `RawEngine` takes one request and gives a stream. The typed handlers of the frontend send
  one item in for a token call and for a JSON call. The wire: `Generate` of OpenEngine 0.2.2 takes
  one request. So a token call or a JSON call with many items in needs new work in three places: a
  route of the frontend that makes the stream, a plugin that sends it, and a wire that carries it.
  For frames this design has the three.
- **Functions and the shape.** The router selects the replica one time, at the start of the call,
  for each shape. Then the call stays on that replica. For a token call the router reads the token
  IDs of the first item in. Cancel, pass-over, hold and drain are the same for each shape. Migration
  sends the input again. With one item in it is as today. With many items in it is not designed in
  this revision: the call ends with the error.
- **A WebSocket session is one call.** The frames in and the frames out are two streams that run at
  the same time.
- **The engine side of a frame call** follows the kind of engine. An engine with its own server gets
  an HTTP request or a WebSocket. An SDK engine gets one OpenEngine stream of frames.
- **The relay does not read a frame.** The plugin can read it: the plugin of a stock server forwards
  each frame, and the robot-policy plugin converts it.
- **A frame session after a loss.** Dynamo cannot recover it, because it does not read the frames.
  The client connects again.

## 8. OpenEngine

OpenEngine is a gRPC contract between an engine and a serving framework. In this design it is the
integration point for an engine with no service. The SDK is on the engine side. The `openengine`
plugin is on the Dynamo side.

![How the OpenEngine contract fits the connection interface. The server information and the model information give the entries. The health names give readiness and loss. Generate is the call of a token entry. Abort is the cancel. KV event sources and load are optional parts. The encoder role gives one more entry. A new exchange of frames is the call of an entry with the frames payload.](design/openengine-mapping.svg)

*Figure 8. OpenEngine and the connection interface. Each row is one part of the contract and the part of the interface that it fills.*

1. **Description.** At connect the plugin reads the server information and the model information. They give the model, the role and the capabilities. From them the plugin makes the entries.
2. **Health.** Readiness not serving with liveness serving is a hold. The two not serving, the end of the watch, or a new engine identity is a loss.
3. **Generate.** Each token request is one Generate stream. A cancel of the call sends Abort with the request id.
4. **KV events and load.** An engine that has KV events and load gives their sources. They are optional parts of the entry. The router uses them.
5. **Encoder.** An engine with the role ENCODER gives an entry with the role Encode. The encoder router of the frontend sends the media to it.
6. **Own operations.** An SDK engine declares its own operations in the server information. They give a second entry, with the frames payload. Each call is one stream of frames in each direction. The operation list and the frames exchange are additions to OpenEngine.

| OpenEngine 0.2.2 | Connection interface | Note |
|---|---|---|
| `Control.GetServerInfo`, `Control.GetModelInfo` | `connect` and the description of each entry | The plugin reads them again at each connect. |
| `grpc.health.v1.Health`: `readiness`, `liveness` | The readiness of an entry, and `lost` | Readiness not serving with liveness serving is a hold. The two not serving is a loss. |
| `Inference.Generate` | `Serving::call` with the tokens payload | One stream for each request. |
| `Control.Abort` | The cancel of the call | By request id. |
| `Control.GetKvEventSources`, `Control.GetLoad` | The KV events and the load of an entry | Optional. The SDK has a ZMQ publisher for KV events. |
| `Control.SubscribeKvEvents` | KV events that the plugin pushes | On the sidecar host only. The direct host uses the ZMQ sources. |
| `Encoder.Encode`, the role `ENCODER` | An entry with the role Encode |  |
| `Encoder.ReleaseEncodedMedia` | A call of the Encode entry that has a release mark | The description says that the entry takes release requests while it is on hold. |
| `Control.LoadLora`, `UnloadLora`, `ListLoras` | The updates in the controls of an entry, and its LoRA list | After a load the plugin gives the new list, and the host publishes the card. |
| `Control.Health` | Not used | The plugin uses the standard health service. |
| `Control.Shutdown` | Never called | `close` does not stop the engine. |
| Operations in the server information (new) | The description of a second entry, with the frames payload | Not in 0.2.2. The engine declares each route, its model rule and if it keeps state. |
| `Frames.Exchange` (new) | `Serving::call` with the frames payload | Not in 0.2.2. One stream of frames in each direction for each exchange or session. |

- **The SDK owns** one gRPC server, the health names, the identity, the checks of each request, one
  terminal event for each stream, the abort list, the drain and the status codes. It has no HTTP
  server. For KV events it has a ZMQ publisher.
- **The plugins of today.** The `trtllm` and `lpx` plugins speak OpenEngine today. They stay plugins
  of their own, on the same client code, until their engines meet the standard contract. The pin on
  a schema release for encoder routing stays in `trtllm`.
- **OpenEngine can change.** The additions for this design are in later releases: operations in the
  server information, the frames exchange, typed sleep, wake and pause calls, and a lifecycle
  state.
- **The limit.** An engine with a different token protocol needs a native plugin, or it adds an
  OpenEngine endpoint. An engine with its own HTTP or WebSocket server is an OpenAI-compatible
  server or a native server. It does not use the frames exchange.

### 8.1 The frames exchange (new)

OpenEngine 0.2.2 has token requests only: one request in, a stream out. No RPC takes a stream in.
So an SDK engine cannot serve a session such as `/v1/realtime` through the contract.

The design adds one RPC, `Frames.Exchange`. It is the image of `Serving::call` with the frames payload: a head and
frames go in, a head and frames come out. Dynamo does not read the frames.

```proto
// Sketch. Not in OpenEngine 0.2.2.
// The names and the fields are not final.
service Frames {
  // One stream for each exchange or session.
  rpc Exchange(stream Frame) returns (stream Frame);
}

message Frame {
  oneof kind {
    Head      head       = 1;  // first, from Dynamo
    ReplyHead reply_head = 2;  // first, from the engine
    string    text       = 3;
    bytes     binary     = 4;
    Close     close      = 5;  // last, each direction
  }
}

message Head {
  string operation = 1;        // a declared operation
  string model = 2;
  string method = 3;
  string path = 4;             // with the query
  map<string, string> headers = 5;
}

message ReplyHead {
  uint32 status = 1;
  map<string, string> headers = 2;
  string subprotocol = 3;
}

message Close {
  uint32 code = 1;
  string reason = 2;
}
```

Rules:

- **One stream is one exchange.** The first message in each direction is a head. Then the frames
  follow. A close is the last message.
- **Cancel.** Dynamo cancels the gRPC call. The handler of the engine stops.
- **Flow control.** HTTP/2 gives it. A large body goes in more than one frame.
- **Optional.** An engine with no operations of its own does not serve this service.
- **Declared.** The engine lists its operations in the server information: the route, the model
  rule, and if the route keeps state on one replica. Dynamo serves each route to the client.

Why one call, and not an HTTP server in the SDK:

- An SDK engine has one server and one contract. The author writes a handler, not a WebSocket
  server.
- One contract has a version and a conformance test. Two servers in one process have two.
- The exchange fits the interface with no conversion: one stream is one `call`.
- Dynamo has this pattern today. The robot-policy plugin ends the WebSocket in the frontend and
  speaks gRPC to its scheduler.

The cost:

- Only a client that speaks OpenEngine can reach an operation of an SDK engine. A plain WebSocket
  tool cannot. The SDK must give a test client.
- OpenEngine gets a part that it does not type. This part must stay small: a head, text and binary
  frames, and a close.
- An RPC that is published stays in the contract.

## 9. What changes against the code of today

| Today | This design |
|---|---|
| Three engine traits: `LLMEngine`, `RawEngine`, `ActionEngine`. Each one repeats the lifecycle hooks | One connection with the lifecycle, written one time. One serving trait with three payloads |
| The engine traits are the interface between an engine crate and a host | The connection is the interface of the hosts. The traits `LLMEngine` and `RawEngine` stay as a supported way to write an engine crate. One bridge presents them as a connection |
| Two phases: a factory, then `start`. `cleanup` must handle an engine that started in part | One phase: `connect` returns a whole connection or an error |
| Two descriptions: `WorkerConfig` from the factory, `EngineConfig` from `start` | One description for each entry |
| 17 hooks on `LLMEngine`, most with a default | `call` on the serving trait. Each other function is an optional part of an entry |
| One engine for each address in direct mode | A list of entries for each engine |
| The build result of a follower node is a task with no engine | A connection with no entries |
| Engine code publishes the model card of a LoRA adapter, in a hook that runs after the endpoint is ready | The entry gives its LoRA list. The host publishes the cards |
| The sidecar process stops after a loss. Only the direct host has a loop | One contract for the two hosts. The direct host connects again in its process. The sidecar process stops as today, and its restart is the next `connect` |
| The host does not limit the time of the factory or of `start` | The host gives a time limit, and it cancels `connect` when it stops |
| The direct host does not try again a configuration that it rejects. On the sidecar host an error stops the process | The direct host tries again slowly, because a remote engine can change. The sidecar process stops as today |
| Each trait has one shape. The token interface and the JSON interface are one in, many out. Many in, many out is a separate trait | One method has each shape, for each payload |
| Each typed endpoint of a model has a router for its own request type. Session affinity is in the routing host of token requests only | One router path for each payload. A frame call is selected by the fewest calls in flight, or by session affinity. The binding table of the frame path is new work |
| OpenEngine 0.2.2 has no RPC with a stream in. It has token requests only | One new OpenEngine RPC carries frames in the two directions, for the operations of an SDK engine |

No sidecar integration must move. The engine crates of the sidecars (vLLM, SGLang, TensorRT-LLM,
LPX, Triton) and the TileRT sidecar stay on the engine traits of today, through the bridge
([section 10.2](#102-the-sidecar-integrations-of-today-stay-supported)). The work of this design is
in the common crate and in the two hosts: the connection interface, the bridge, and hosts that
read connections. A crate moves to `connect` when it needs a function that only `connect` gives.

For the other users of the engine traits the move to `connect` is as before: the robot policy
crate, the mocker example, the Python binding, and the crates of the open pull requests for the
`openai` plugin and TokenSpeed.

## 10. The sidecars of today

This section is for the sidecars that Dynamo has today. It shows how each one connects through
this interface, and how its integration stays supported with no change in its engine crate.

### 10.1 How the sidecars of today connect

A sidecar of today is the sidecar host of this design. It stays a process beside the engine. It
keeps its binary, its flags, its launch scripts and its deployment files. Its engine crate has two
paths. It can stay on the engine traits of today: one bridge presents them as a plugin with
`connect`. Or the crate is written with `connect`. The tables below show the plugin that the host
sees. They are the same for the two paths.

![The two hosts of a plugin. On the direct host the frontend process holds the plugin, and a request goes from the frontend to the engine. On the sidecar host a sidecar process beside the engine holds the same plugin. The frontend finds the sidecar worker in the shared discovery and sends each request through the request plane.](design/hosts.svg)

*Figure 9. The two hosts. The plugin is the same. The direct host is the frontend process. The sidecar host is a sidecar of today.*

1. **One plugin.** An engine crate has one plugin. The plugin lists the hosts that it supports. Its code is the same on the two hosts: connect, and Serving.call.
2. **Direct host.** The frontend process holds the plugin. The host loop calls connect, and the router calls Serving.call. No sidecar is in the request path.
3. **Sidecar host.** A sidecar of today is this host. The sidecar process holds the plugin. It calls connect at its start, and it makes one worker for each entry.
4. **A request through a sidecar.** The worker registers the card of its entry in the shared discovery. The frontend finds the worker there. A request goes through the request plane to the worker, and the worker calls Serving.call.
5. **After a loss.** Direct host: withdraw, close, wait, and connect again, in the frontend process. Sidecar host: withdraw, close, and the process stops. Its restart is the next connect.
6. **What needs a sidecar.** The JSON payload, a follower node, KV events that the plugin pushes, and state that frontends share. An entry with the frames payload needs the direct host.

Step for step:

| Today | In this design |
|---|---|
| The binary reads its flags and builds its engine through the plugin of the engine crate, for a sidecar target | The same. The flags are the settings of the target |
| It calls the factory of the plugin, and then `start` of each engine | It calls `connect`. While the engine starts, `connect` gives an error, and the worker calls it again until the startup deadline |
| The build result is a list of engines, or a task for a follower node | The connection has a list of entries, or no entry for a follower node |
| One worker for each engine. It registers the model card in the shared discovery and serves the requests of the request plane | One worker for each entry. The description of the entry gives the card. A request of the request plane is one `call` of the serving object |
| The worker follows `readiness`: the engine leaves discovery while it takes no new requests | The same signal. It is the readiness of the entry |
| KV events, load, metrics, the canary and the control routes each have a hook of the engine | They are the optional parts of the entry |
| After `engine_lost` the worker withdraws, runs `cleanup`, and the process exits with the code 1 | After `lost` the worker withdraws, calls `close`, and the process exits with the code 1 |
| The request path: client, frontend, request plane, sidecar, engine | The same on this host. On the direct host the frontend calls the same plugin, and no sidecar is in the path |

Each sidecar (read in the source, not run; `main` at `905cc60`):

| Sidecar | Engine side | What its connection gives | Direct host |
|---|---|---|---|
| `vllm` | The gRPC token server of vLLM; KV events over ZMQ | One token entry, with its LoRA adapters. Controls: sleep, wake, pause, resume. Updates: LoRA adapters and weights | Planned |
| `sglang` | The gRPC token server of SGLang; KV events over ZMQ | One token entry | Yes, today |
| `trtllm` | OpenEngine | A token entry for the leader. No entry for a follower node. An entry with the role Encode for an encoder | No. It lists the sidecar host only |
| `lpx` | OpenEngine | One token entry | No. It lists the sidecar host only |
| `triton` | KServe gRPC | One JSON entry for each model | Planned: it needs the dispatch for the JSON payload |
| `tilert` (experimental) | One vLLM prefill server and one TileRT decode server | One token entry. The target has the two addresses. Today its engine is in the sidecar crate, with no plugin | No |

- **A deployment does not change.** The pod has the engine and its sidecar. The frontend finds the
  worker in the shared discovery, and the request goes through the request plane.
- **One plugin, two hosts.** A plugin lists the hosts that it supports. The engine crate is written
  one time. To move an engine from the sidecar host to the direct host is a change of the
  deployment, not of the plugin.
- **One frontend uses one host kind.** A frontend in direct mode uses process-local discovery: its
  engines are listed, not discovered. So it does not see sidecar workers. A deployment with the two
  kinds runs a frontend for each kind.
- **Why a sidecar stays.** A deployment of today must continue to work. And the direct host does not
  have each function: the JSON payload, a follower node, KV events that the plugin pushes, LoRA load
  with no shared volume, and state that frontends share. The table of functions for each host has
  the list.
- **What a sidecar does not serve.** An entry with the frames payload.

### 10.2 The sidecar integrations of today stay supported

The sidecar integrations of today stay supported. An engine crate of today has a factory and an
engine object with the trait `LLMEngine` or `RawEngine`. It does not have to change. One bridge
(working name `TraitBridge`) is written one time in the common crate. It presents the factory of an
engine crate as a plugin with `connect`. So the hosts read one interface, and no engine crate must
move.

The map of the bridge (the hooks were read in `lib/backends/common/src/engine.rs` and
`plugins.rs`, `main` at `905cc60`; the bridge was not written):

| The interface of today | What the bridge gives to the host |
|---|---|
| The factory of the plugin, then `start` of each engine | `connect`. The bridge calls the factory and then `start`. If one of them gives an error, the bridge calls `cleanup` for each engine that it started, and `connect` gives the error |
| A build result with a list of engines, each with its `WorkerConfig` | One entry for each engine |
| A build result for a follower node: a task with no engine | A connection with no entries. The bridge runs the task with the runtime handle of the target. `lost` resolves when the task ends. `close` cancels the task |
| `WorkerConfig` from the factory and `EngineConfig` from `start` | The description of the entry |
| `generate` and `abort` of `LLMEngine` | `call` with the tokens payload. The bridge joins the head and the one item in to the request of today. A cancel of the call context gives `abort`, through the call wrapper (`EngineAdapter`), as today |
| `generate`, `abort` and `tensor_model_config` of `RawEngine` | `call` with the JSON payload. The tensor configuration is in the description |
| `readiness` | The readiness of the entry |
| `engine_lost` | `lost` of the connection. It resolves with the error of the first engine that reports a loss |
| `cleanup` | `close` calls `cleanup` of each engine, one time |
| `kv_event_sources` | The KV event sources of the entry: ZMQ addresses, or a stream that the engine pushes |
| `setup_metrics` | The load source of the entry. The bridge gives the engine its publisher and its metrics registry, as the worker does today |
| `health_check_payload` | The canary of the entry |
| `supported_controls`, `validate_engine_control`, `engine_control`, `supported_updates`, `engine_update` | The controls of the entry |
| `is_cleanup_request` | The field of the description that says that the entry takes release requests while it is on hold |
| `on_endpoint_ready` | The bridge makes the endpoint from the runtime handle of the target and the names in the `WorkerConfig`. It calls the hook in `connect`, before the host registers the entry. Only the vLLM crate uses this hook. It publishes the cards of its LoRA adapters itself, as today, so its entry gives no LoRA list |
| `is_quiescent` | No part of an entry. No engine crate in the repository gives it. The drain of a prefill worker uses its time budget, as today |

- **For an operator nothing changes.** Each sidecar keeps its binary, its flags, its launch scripts
  and its deployment files.
- **For an engine crate nothing changes.** The `register` call, the factory, the engine object and
  the tests stay. The registry puts each factory in the bridge. The entry points `run` and
  `run_engine` of the sidecar runner stay, and they make the bridge. So the TileRT sidecar, which
  has no plugin, stays too.
- **The six sidecars.** `vllm`, `sglang`, `trtllm`, `lpx`, `triton` and `tilert` run through the
  bridge. `sglang` keeps the direct host, which it lists today.
- **One host path.** The sidecar worker and the direct host read connections only. They have no
  second path for the engine traits.
- **A cancel during `connect`.** A factory of today must be safe to cancel. `start` is not: the
  worker of today lets a `start` in flight complete. The bridge does the same. Then it calls
  `cleanup`, and `connect` ends.
- **What the bridge does not give.** An entry with the frames payload, a call with many items in,
  and a LoRA list that the host publishes. The traits of today take one request for a call, so the
  description of a bridged entry says: one item in. A crate that needs one of these functions moves
  to `connect`. The move is one crate at a time. This design sets no date for it.
- **A new engine uses `connect`.** The engine traits stay for the crates that use them today.
- **`ActionEngine` is not in the bridge.** It is experimental, and only the direct host serves it.
  So it is not a sidecar integration. Its engines move to the frames payload.

## 11. Status and open points

**Status.** This is a design. Nothing was built or run.

**Review.** One review read an earlier text against the source (`main` at `905cc60`) on 15 December,
before section 8.1 was written. Its result: the shape of the connection, the entry and the call
holds, and nothing in the source shows that it cannot work. But the text was not ready for a team
review. This revision answers the points of that review. Four answers are decisions of the design
owner: the last four items of the list "Settled". The other answers are proposals. No review has
read this revision.

**Names.** This revision has new names: the payloads frames and JSON (before: bytes and raw),
`Description` (before: `Registration`), `LoraAdapter` (before: `Adapter`), `Serving<P>` and
`EntryServing` (before: `Engine<P>` and `Serving`), `CallContext` (before: `Context`), and
`Frames.Exchange` (before: `Operations.Call`). The three kinds of engine have names in place of
level numbers. The names `TokenEngine` and `PassthroughEngine` are not used.

**Read in the source, not run** (`main` at `905cc60`).

- The three engine traits and their hooks (`lib/backends/common/src/engine.rs`), and the loop of
  the direct host with its wait times, its factory rule and its path for a rejected configuration
  (`lib/backends/common/src/direct.rs`).
- The generic router with its path for a stream in and its final step
  (`lib/runtime/src/pipeline/network/egress/push_router.rs`), and the routers of the realtime and
  action sessions (`lib/frontend/discovery/src/watcher.rs`).
- Session affinity in the routing host of token requests (`lib/router/host/src/routing_host.rs`).
- The worker of the sidecar host and its runner (`lib/backends/common/src/worker.rs`,
  `lib/sidecar/common/src/run.rs`), the call wrapper of an engine
  (`lib/backends/common/src/adapter.rs`), the sidecar crates (`lib/sidecar`), and the host list of
  each plugin (`lib/backends/*/src/plugin.rs`).
- The service list of OpenEngine 0.2.2.

**Settled.**

- The request path of the direct host has no sidecar. The sidecar host stays: for the deployments
  of today, and for the functions that the direct host does not have.
- The sidecar integrations of today stay supported (decision of the design owner, 15 December).
  The bridge of [section 10.2](#102-the-sidecar-integrations-of-today-stay-supported) is the
  proposal for how.
- One engines file with a version gives the type, the settings and the operations of each group.
- Chat and completions stay typed at the frontend. No typed handler is removed.
- A route that keeps state on one replica uses session affinity (the header
  `x-dynamo-session-id`). For a frame call the binding table is new work
  ([section 3.3](#33-the-router-path-of-a-frame-call)).
- A new engine with no service uses an OpenEngine backend SDK.
- An SDK engine serves its own operations through one OpenEngine exchange of frames. The SDK has no
  HTTP server. An engine with its own server keeps HTTP and WebSocket.
- Each payload has each stream shape: one item or many, in and out. The interface fixes no shape
  (decision of the design owner, 15 December). The earlier rule "OpenEngine gets no token RPC with
  a stream in" is open again: see the open points.
- The three integration points, each with a version and a capability report.
- TokenSpeed and the encoder role are in scope.
- The serving trait has three payloads. The third is JSON: JSON values in and out. In the interface
  of the hosts it takes the place of `RawEngine`.
- On the sidecar host the loop is the process and its supervisor. The worker is not written again
  for a loop in the process.
- A LoRA adapter is a model card under an entry. It is not an entry. A change of the LoRA list stops
  no call.
- A connection can have no entries, for a follower node. Only the sidecar host accepts it.

**Proposals of this revision, not confirmed.**

1. The plugin is an object with the method `connect`. So it can keep state between two connections,
   which an engine that dials the frontend needs.
2. The router path of a frame call: the head as the first item of the stream, the routing policy in
   the description, a key for each entry, and a binding table on the session-affinity crate.
3. The field lists and the rules of a call.
4. The values of the time limits.
5. The SDK has a ZMQ publisher for KV events.
6. The hook `is_cleanup_request` becomes a field of the description.
7. The rule for an OpenAI-compatible server that lists more than one model.
8. The JSON payload on the direct host is planned work, not a decision.
9. The bridge for the engine traits of today, and its map of each hook. That a new engine uses
   `connect` and not the traits.
10. The head and the items of the tokens payload and of the JSON payload, the shapes in the
    description, and no migration for a token call with many items in.

**Open points.**

1. The fields of the frames exchange, and the OpenEngine release that adds it. The rules of
   OpenEngine for a new RPC were not read.
2. A dispatch for the JSON payload in the direct host. Until it exists, the sidecar host serves a
   JSON entry.
3. Engine metrics of many replicas in one frontend. The host must add a replica label to the metrics
   text of each engine and merge the families.
4. The sync of call counts and session bindings between frontends.
5. A WebSocket session that fails after the upgrade starts no pass-over.
6. Not read for this revision: the pull requests for TokenSpeed and for the `openai` plugin, and
   what the SGLang server reports when it stops taking requests.
7. The names in the code are working names.
8. The bridge was not written. Not checked: that the bridge can give the metrics hook the same
   registry and publisher as the worker of today, and that the endpoint that it makes in `connect`
   is equal to the endpoint that the worker makes.
9. If the engine traits of today get an end date. This design gives none.
10. A token RPC with a stream in for OpenEngine. An earlier decision was that OpenEngine gets none.
    Each payload now has each shape, so an SDK engine that serves a token call with many items in
    needs such an RPC. The design owner must decide.
11. The routes of the frontend that send many items in for a token call or a JSON call. No typed
    handler does this today.

**Limits.**

- An entry with the frames payload is served by the direct host only.
- An entry with the JSON payload is served by the sidecar host, until the direct host has a dispatch
  for it.
- The planner in direct mode and authentication between the frontend and an engine are not in this
  design.
