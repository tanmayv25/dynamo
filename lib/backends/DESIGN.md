# Custom engines in Dynamo: the engine connection interface

**Status:** proposal, 15 December 2026. Nothing in this document is implemented. It gives a target
design. It does not describe the code on `main`. [Section 10](#10-status-and-open-points) lists
what was checked in the source and what is open.

## 1. Goals

Dynamo must serve an engine that it does not know, with each Dynamo function that the engine can
support. Today an engine author chooses between three engine traits, two hosts and more than one
build shape. This design replaces them with one interface.

- **One interface.** One contract between Dynamo and an engine. It is the same for each engine type
  and for each host.
- **All functions.** A custom engine gets each Dynamo function that its capabilities permit:
  KV-aware routing, the prefill and decode split, migration, cancellation, load and health.
- **Three types of engine.** An engine with no serving layer, an engine with an OpenAI-compatible
  serving layer, and an engine with a native serving layer. An engine can support only a part of
  the capabilities.
- **A direct request path.** A request goes from the frontend to the engine service. No sidecar is
  in the request path.
- **Each stream shape.** One in and one out, one in and many out, many in and many out, through the
  same interface.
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
| Connect | A plugin has one entry point, `connect`. The host calls it again after each loss. So a reconnect is the usual path, not a special case. |
| Entries | A connection lists what the engine serves. An entry is one model on one payload. One engine can have many entries. |
| One call | Each entry serves through one method, `call`. A head and a stream go in. A head and a stream come out. |
| Two payloads | Tokens: Dynamo reads the IDs and gives all its functions. Bytes: Dynamo forwards the call and does not read it. |
| One router | Each call goes through the router. The policy of the router follows the payload. |

## 3. High-level architecture

The request path has three parts: the client, the Dynamo frontend and the engine service. No sidecar
is in the path. The plugin is code in the frontend process. It is the client of one engine.

![High-level architecture. The Dynamo frontend holds the HTTP service, the token pipeline, the relay, the router and the host loop. Each request goes through the router: a token request after the token pipeline, a byte request after the relay. A plugin gives one connection for each engine address. The connection lists entries with a tokens payload or a bytes payload. The engine is a separate service.](design/architecture.svg)

*Figure 1. The architecture. Green borders mark the token path. Dashed lines are state and KV events. The lane at the top of the frontend is the path of a byte request. It does not use the token pipeline, but it uses the same router.*

1. **Engine service.** The engine is a separate service. Dynamo is its client. No engine runs in a Dynamo process.
2. **Plugin.** A plugin has one entry point, connect. It reads what the engine serves. It returns one connection for one engine address.
3. **Entries.** The connection lists entries. An entry is one model on one payload: tokens that Dynamo reads, or bytes that Dynamo forwards.
4. **Host loop.** The host connects, registers the entries and follows their state. After a loss it withdraws them and connects again. The two hosts run the same loop.
5. **Token request.** Dynamo owns the API, the chat template and the tokenizer. The router selects a replica with the token IDs. The entry sends them. KV events go back to the router.
6. **Byte request.** The relay makes the call head and does not read the body. The same router selects a replica: by load, or by session affinity. One call is one HTTP exchange or one WebSocket session.

### 3.1 Units and owners

| Unit | Owner | Interface | Job |
|---|---|---|---|
| HTTP service | Dynamo | The routes of the client | It finds the model and the entry for each request. |
| Token pipeline | Dynamo | The `tokens` payload | Chat template, tokenizer, parsers. It makes the token request and the text of the reply. |
| Relay | Dynamo | The `bytes` payload | It makes the call head and forwards the frames. It does not read a body, and it does not select a replica. |
| Router | Dynamo | The two payloads | It selects the replica for each call and passes over a replica that fails. Tokens: KV-aware routing, the prefill and decode split, migration. Bytes: load and session affinity. |
| Host loop | Dynamo | `connect`, `entries`, `lost`, `close` | It connects, registers, holds, withdraws and connects again. It is the same on the two hosts. |
| Plugin | Dynamo repository, one for each engine type | `connect` | It speaks the protocol of the engine. It has no reconnect code. |
| Connection | The plugin | `entries`, `lost`, `close` | One life of one connection to one engine address. |
| Entry | The plugin | Registration, serving, readiness, optional parts | One model on one payload, with its own model card. |
| Engine service | The engine team | OpenEngine, an OpenAI-compatible API, or a native API | The model and inference. It owns its state. |

The two hosts are the frontend in direct mode (the direct host) and the sidecar worker (the sidecar
host).

### 3.2 One router for the two payloads

Each call goes through the router. The token pipeline and the relay prepare a call. They do not
select a replica.

- **Tokens.** The router reads the token IDs. So it can use KV-aware routing, the prefill and decode
  split, and migration.
- **Bytes.** The router does not read the body. It selects by load. A route that keeps state on one
  replica uses session affinity.
- **The two payloads.** The router follows the readiness of each entry, passes over a replica that
  fails, and counts the calls in flight. This logic is written one time.

The router type of today is generic over the request type. It has a path for one item in and a path
for a stream in, and it calls the engine through a final step that the host supplies. The WebSocket
sessions of today (realtime, actions) use it. The path for a stream in selects by round robin or at
random only.

## 4. The units and their interfaces

The interface has three units: the plugin, the connection and the entry. Each entry has one serving
object. The names in the code are working names, but for `TokenEngine` and `PassthroughEngine`.

![The units of the interface. The host calls connect of the plugin. The plugin returns a connection with the methods entries, lost and close. Each entry has a registration, a readiness signal, optional parts, and one serving object with one method, call. The payload is tokens or bytes.](design/units.svg)

*Figure 2. The units. The plugin, the connection and the entry are the same for each engine type. Only the payload of the call is different.*

1. **connect.** The host calls connect with the address, the settings and a time limit. The plugin returns a whole connection or an error. Nothing half-built crosses the interface.
2. **Connection.** entries gives what the engine serves. lost resolves when that description can be stale. close closes the client. It does not stop the engine.
3. **Entry.** The registration is the data for the model card. Readiness is a watch of one boolean. False is a hold: no new work, and open calls continue.
4. **Serving.** Each entry has one serving object with one method, call. A head and a stream go in. A head and a stream come out.
5. **Payload.** The payload sets the types. With tokens, Dynamo reads the IDs and gives all its functions. With bytes, Dynamo forwards the call and does not read it.
6. **Optional parts.** An engine gives only what it has: KV event sources, load, controls, a canary. They are data on the entry. So the capability report needs no more calls.

```rust
// The plugin. One entry point. The host calls it again after each loss.
async fn connect(target: &EngineTarget) -> Result<Box<dyn EngineConnection>, DynamoError>;
// EngineTarget: the address, the settings of the group, the host kind,
// the instance id and the time limit.

// One connection to one engine address.
trait EngineConnection {
    fn entries(&self) -> Vec<Entry>;        // what the engine serves
    async fn lost(&self) -> DynamoError;    // resolves: withdraw, then connect again
    async fn close(&self);                  // closes the client; never stops the engine
}

// One model on one payload.
struct Entry {
    registration: Registration,                 // model, names, role, operations
    serving: Serving,                           // the serving object
    readiness: Option<watch::Receiver<bool>>,   // false: hold
    kv_events: Vec<KvEventSource>,              // optional parts:
    load: Option<LoadSource>,                   //   an engine gives
    controls: Option<Controls>,                 //   only what it has
    canary: Option<Canary>,
}

// One serving trait. The payload P sets the four types.
trait Engine<P: Payload> {
    async fn call(&self, head: P::Head, input: Stream<P::In>, ctx: Context)
        -> Result<(P::ReplyHead, Stream<P::Out>), DynamoError>;
}

enum Serving {
    Tokens(Arc<dyn Engine<Tokens>>),   // the name TokenEngine stays for this payload
    Bytes(Arc<dyn Engine<Bytes>>),     // the name PassthroughEngine stays for this payload
    // RawEngine (tensors) stays on the sidecar host. It can become a third payload.
}
```

### 4.1 Rules of each interface

| Interface | Called by | Rules |
|---|---|---|
| `connect(target)` | The host loop, each time it has no connection | It returns a whole connection or an error. An error is normal while the engine starts. It obeys the time limit of the target. It does not wait for a slow engine: the host tries again. |
| `entries()` | The host, after `connect` | The list is for the life of the connection. Two entries of one connection have different endpoint names. |
| `lost()` | The host, while it serves | It resolves one time: when the connection ends, or when what `connect` reported can be stale. It is for the whole address. |
| `close()` | The host: after a loss, and when the host stops | It closes the client and ends the open calls. It does not stop the engine. It obeys a time limit. |
| `readiness` of an entry | The host follows the watch | False is a hold: no new work, open calls continue, the card stays. No signal means always ready. |
| `Engine::call` | The router, after it selects the entry of the request | A head and a stream in, a head and a stream out. A cancel is the context of the call. No reply changes the state of an entry. |
| Optional parts of an entry | The router, the metrics, the control routes | KV event sources, load, controls, canary. An absent part turns its function off, and the report says so. |

### 4.2 One serving trait, two payloads

A separate trait for pass-through is not necessary. The shape of a call is the same for each engine:
a head and a stream go in, a head and a stream come out. So one trait is sufficient.

The payload is not the same. Dynamo must read token IDs for KV-aware routing, for the prefill and
decode split, and for migration. If tokens were bytes, Dynamo would parse each chunk again, and the
compiler could not check the types. Thus the trait has a payload parameter, and the tokens stay
typed.

The frontend prepares the two payloads in two units, the token pipeline and the relay. Then the two
paths meet at one router. The reason for two units is the work of Dynamo, not the interface: Dynamo
does more work on a payload that it can read.

| Payload | Head in | Stream in | Head out | Stream out | Dynamo reads it |
|---|---|---|---|---|---|
| **Tokens** (`TokenEngine`) | The request after the tokenizer: token IDs, sampling values, stop rules | Empty today | None | Token chunks: IDs, finish reason, usage | Yes |
| **Bytes** (`PassthroughEngine`) | Verb, path, query, headers, model name | Frames: text, binary, close | Status, headers, subprotocol | Frames: text, binary, close | No |

## 5. The loop: connect, serve, connect again

A client of a remote service must expect that the service stops and starts again. So the loop is a
part of the interface. The host owns it. A plugin implements `connect` only.

![The host loop. Connect, register, serve. A readiness of false gives a hold. A loss gives withdraw, close, wait, and connect again. An error of connect also goes to wait.](design/host-loop.svg)

*Figure 3. The loop. It is a part of the interface: a plugin implements `connect`, and the host owns each other step. A plugin has no reconnect code.*

1. **Connect.** The host calls connect. An error is normal while the engine starts. Then the host waits and connects again.
2. **Register.** The connection gives the entries. The host makes one model card for each entry. It prints the report: each function, on or off, with the reason.
3. **Serve.** Requests go to the entries. The host follows the readiness of each entry and the loss signal of the connection.
4. **Hold.** Readiness is false: the engine cannot take new work now, but what connect reported is still true. The host stops placement. Open calls continue.
5. **Lost.** The connection ends, or what connect reported can be stale: the engine started again, or its identity changed. The host withdraws all entries of the address.
6. **Connect again.** The host closes the connection, waits and connects again. Each new connection reads the engine again. So no stale fact stays in Dynamo.

Rules:

- **Hold.** The engine cannot take new work now, but what `connect` reported is still true. The
  entry keeps its card. Open calls continue.
- **Loss.** What `connect` reported can be stale. The host withdraws each entry of the address and
  builds the connection again.
- **Time limits.** `connect` and `close` have a time limit. The host cancels a `connect` when the
  host stops.
- **No stale facts.** Each connection reads the engine again: its identity, its model, its role and
  its KV sources.
- **Rejected description.** If the host rejects what the engine reports, it prints the reason and
  tries again slowly. A remote engine can change while the frontend runs.
- **Two hosts, one loop.** The sidecar worker and the frontend in direct mode run this loop. They
  differ in where a request comes from and where the cards are registered.

## 6. Three levels of integration

An engine is one of three types. Each type has one integration point. Each point ends at the same
interface in Dynamo: a connection with a list of entries.

| Level | The engine has | Integration point | The author writes | Plugin | Payload | What has a version |
|---|---|---|---|---|---|---|
| 1 | No service | The OpenEngine backend SDK | One backend class. No Dynamo code | `openengine` | Tokens. Bytes for the operations that it declares | The OpenEngine schema revision |
| 2 | An OpenAI-compatible service | The engines file | Configuration. No code | `openai` | Bytes. Chat and completions stay typed at the frontend | The `version` field of the engines file |
| 3 | A native service | The plugin interface | A plugin crate in the Dynamo repository | Its own, for example `vllm`, `sglang`, `tokenspeed` | Tokens, or bytes | The Dynamo release |

### 6.1 Level 1: an engine with no service

The engine has a model and a scheduler, but no server. The author uses the OpenEngine backend SDK.
The SDK serves the OpenEngine contract from the process of the engine.

- The author writes one backend class: a description, `generate` and `abort`.
- Optional: KV events, load, controls, the encoder role, and handlers for its own operations.
- An operation is a route of the engine, for example a WebSocket session. Dynamo serves the route
  to the client. The frames go to the handler through one OpenEngine call
  ([section 8.1](#81-the-call-for-frames-new)).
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

![Level 1. An engine with no service uses the OpenEngine backend SDK. The author writes one backend class. The SDK serves OpenEngine over gRPC. The openengine plugin of Dynamo connects and returns a token entry. KV events and load go to the router. The operations of the engine use one OpenEngine call for frames, so the SDK has no HTTP server.](design/level-1-no-service.svg)

*Figure 4. Level 1: an engine with no service. Dashed lines are optional parts.*

1. **What the author writes.** The engine has no server. The author writes one backend class: a description, generate and abort. The author writes no Dynamo code.
2. **The SDK serves.** The SDK owns one gRPC server, the health names, the identity, the checks of each request and the drain. It serves the OpenEngine contract. It has no HTTP server.
3. **connect.** The openengine plugin reads the server information, the model information and the health. It returns one token entry for the model.
4. **A request.** Dynamo applies the chat template and the tokenizer. The entry calls Generate with token IDs. Token IDs come back as a stream, and Dynamo makes the text.
5. **All functions.** KV events and load go to the router. So the engine gets KV-aware routing, the prefill and decode split, and migration.
6. **Own operations.** The backend can also declare its own routes, for example a WebSocket session. Dynamo serves the route to the client. The entry with the bytes payload sends the frames through one OpenEngine call. The same router selects its replica.

### 6.2 Level 2: an engine with an OpenAI-compatible service

The engine has its own HTTP server with OpenAI routes. vLLM-Omni is an example. The server does not
change. The operator adds a group to the engines file.

- Dynamo has one plugin for all such servers, `openai`. Its probe is `GET /v1/models`, with one
  model in the answer.
- The entry has the bytes payload. Its operations are the routes of the server.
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

![Level 2. An engine with an OpenAI-compatible service needs configuration only. The openai plugin asks for the model list and returns one entry with the bytes payload. Chat stays typed at the frontend. Other routes pass through the relay. The router selects the replica for each call.](design/level-2-openai-service.svg)

*Figure 5. Level 2: an engine with an OpenAI-compatible service. The top lane is the path of a route that has no typed handler.*

1. **Configuration only.** The server exists and does not change. The operator adds one group to the engines file: the type openai and the URL. No code is necessary.
2. **connect.** The openai plugin asks GET /v1/models. It expects one model. If the server does not answer, the host waits and connects again.
3. **Entry.** The plugin returns one entry with the bytes payload. Its operations come from a default table in the plugin. The engines file can add or remove an operation.
4. **Chat.** Chat and completions stay typed. The handler checks the request and forwards the JSON of the client. It reads the SSE reply for usage and the time to the first token.
5. **Other routes.** Speech, images, video and realtime pass through. The relay forwards the bytes. The router selects the replica, by load or by session affinity.
6. **Limits.** The server keeps its tokenizer, so Dynamo does not see token IDs. KV-aware routing, the prefill and decode split and token migration are off. The report says so.

### 6.3 Level 3: an engine with a native service

The engine has a server with its own protocol. vLLM and SGLang have a gRPC token server with KV
events over ZMQ. The server does not change. A plugin crate in the Dynamo repository speaks its
protocol.

- The plugin implements `connect` and the conversion in `call`.
- With the tokens payload the engine gets all Dynamo functions.
- A plugin can also give a bytes entry and read the frames. The robot-policy plugin does this: it
  reads the frames of a session and speaks gRPC to its scheduler.
- The direction of the connection is a choice of the plugin. For TokenSpeed the frontend binds and
  the engine dials. Then `connect` waits for the engine in the time limit.
- A native server can also add an OpenEngine endpoint. Then it uses level 1 and needs no plugin of
  its own.

```rust
// Sketch of a plugin crate: lib/backends/<engine>
async fn connect(target: &EngineTarget)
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

impl Engine<Tokens> for NativeTokens {
    async fn call(&self, request, _input, ctx) -> ... {
        // Convert the request to the native form.
        // Send token IDs. Convert each native
        // chunk to a token chunk.
    }
}
```

![Level 3. An engine with a native service keeps its protocol. A plugin crate in the Dynamo repository speaks that protocol. It returns a token entry, the addresses of the KV events, and the state from the health service of the engine.](design/level-3-native-service.svg)

*Figure 6. Level 3: an engine with a native service. The example is a gRPC token server with KV events over ZMQ, as vLLM and SGLang have.*

1. **The server keeps its protocol.** The engine has a native server with its own token protocol. It does not change. No sidecar is in the request path.
2. **A plugin crate.** A plugin crate in the Dynamo repository speaks that protocol. It implements connect and the conversion in call. It is linked into the frontend.
3. **connect.** connect reads what the server reports. A fact that the server does not report comes from the settings of its group in the engines file. An example is the role of a vLLM engine.
4. **A request.** The entry has the tokens payload. So Dynamo keeps the API, the chat template and the tokenizer. The plugin sends token IDs in the native form.
5. **KV events.** The entry lists the ZMQ addresses of the KV events. The router subscribes to them. So this engine gets all functions.
6. **State.** The plugin follows the health service of the engine. Not ready gives a hold. The end of the connection gives a loss, and the host connects again.

### 6.4 Functions for each level

A function goes with a payload and with a capability, not with an engine name. The frontend prints
one report at setup: each function, on or off, with the reason.

| Dynamo function | Level 1: SDK | Level 2: OpenAI service | Level 3: native, tokens |
|---|---|---|---|
| Replica selection, hold, withdraw, connect again | Yes | Yes | Yes |
| Request checks, cancel, traces | Yes | Yes | Yes |
| OpenAI API, chat template, tokenizer and parsers of Dynamo | Yes | No. The server uses its own | Yes |
| KV-aware routing | Yes, with KV events | No | Yes, with KV events |
| Prefill and decode split | Yes | No | Yes |
| Migration after the first token | Yes | No | Yes |
| Usage and the time to the first token | Yes | In part: for chat and completions | Yes |
| The engine's own routes, HTTP and WebSocket | Yes, through the OpenEngine call for frames | Yes | In part: if the plugin gives a bytes entry |
| Session affinity for a route that keeps state | Yes, on a bytes entry | Yes | In part: on a bytes entry |

### 6.5 Versions of the integration points

| Integration point | Version | Rule |
|---|---|---|
| OpenEngine backend SDK | `schema_revision` and `minimum_client_revision` of OpenEngine | The plugin refuses an engine whose minimum is above the revision of the plugin. The message names the two revisions. |
| Engines file | The `version` field of the file | The frontend refuses a file with a version that it does not know. |
| Plugin interface | The Dynamo release | A plugin crate is in the Dynamo repository and is built with the frontend. Plugins are not linked at run time. |

## 7. Streams: many in, many out

The method `call` takes a stream and returns a stream. So one method has each stream shape. A new
shape needs no new trait.

![Three stream shapes through one call. One frame in and one frame out. One frame in and many frames out. Many frames in and many frames out at the same time. The router selects a replica one time for each call.](design/streams.svg)

*Figure 7. Three stream shapes through one method. The top lane is the stream in. The bottom lane is the stream out.*

1. **One in, one out.** A JSON request is one frame in. Its reply is one frame out. The head has the verb, the path, the headers and the model name.
2. **One in, many out.** An SSE reply or an audio reply is many frames out. The payload can be JSON, audio, multipart or bytes. A token request has this shape too: one request in, token IDs out.
3. **Many in, many out.** A WebSocket session, for example /v1/realtime, sends frames in the two directions at the same time. The whole session is one call. For an SDK engine it is one OpenEngine stream.
4. **One replica for a call.** The router selects the replica one time, at the start of the call. A call stays on its replica. A route that needs state from an earlier call uses session affinity: the header x-dynamo-session-id keeps the session on one replica.
5. **The end of a call.** A client that drops cancels the call. When the host withdraws a replica, an open WebSocket session gets the close code 1012.

| Shape | Example | Stream in | Stream out | Payload |
|---|---|---|---|---|
| One in, one out | A JSON request with a JSON reply | 1 frame | 1 frame | Bytes |
| One in, many out | Chat with SSE, speech audio, a video download | 1 frame | Many frames | Bytes |
| One in, many out | A token request | Empty: the request is the head | Many token chunks | Tokens |
| Many in, one out | An upload in parts | Many frames | 1 frame | Bytes |
| Many in, many out | A WebSocket session: `/v1/realtime`, a robot policy | Many frames | Many frames | Bytes |

- A WebSocket session is one call. The frames in and the frames out are two streams that run at the
  same time.
- The engine side of a byte call follows the level. An engine with its own server gets an HTTP
  request or a WebSocket. An SDK engine gets one OpenEngine stream of frames.
- The router selects the replica one time, at the start of the call. Then the call stays on that
  replica.
- The relay does not read a frame. The plugin can read it: the plugin of a stock server forwards
  each frame, and the robot-policy plugin converts it.
- The tokens payload has one request in today. The call has a place for a stream in, but a token
  engine that takes a stream in is not designed here. OpenEngine gets no token call with a stream
  in.
- Dynamo cannot recover a byte session after a loss, because it does not read the frames. The
  client connects again.

## 8. OpenEngine

OpenEngine is a gRPC contract between an engine and a serving framework. In this design it is the
integration point for an engine with no service. The SDK is on the engine side. The `openengine`
plugin is on the Dynamo side.

![How the OpenEngine contract fits the connection interface. The server information and the model information give the entries. The health names give readiness and loss. Generate is the call of a token entry. Abort is the cancel. KV event sources and load are optional parts. The encoder role gives one more entry. A new call for frames is the call of an entry with the bytes payload.](design/openengine-mapping.svg)

*Figure 8. OpenEngine and the connection interface. Each row is one part of the contract and the part of the interface that it fills.*

1. **Description.** At connect the plugin reads the server information and the model information. They give the model, the role and the capabilities. From them the plugin makes the entries.
2. **Health.** Readiness not serving with liveness serving is a hold. The two not serving, the end of the watch, or a new engine identity is a loss.
3. **Generate.** Each token request is one Generate stream. A cancel of the call sends Abort with the request id.
4. **KV events and load.** An engine that has KV events and load gives their sources. They are optional parts of the entry. The router uses them.
5. **Encoder.** An engine with the role ENCODER gives an entry with the role Encode. The encoder router of the frontend sends the media to it.
6. **Own operations.** An SDK engine declares its own operations in the server information. They give a second entry, with the bytes payload. Each call is one stream of frames in each direction. The operation list and this call are additions to OpenEngine.

| OpenEngine 0.2.2 | Connection interface | Note |
|---|---|---|
| `Control.GetServerInfo`, `Control.GetModelInfo` | `connect` and the registration of each entry | The plugin reads them again at each connect. |
| `grpc.health.v1.Health`: `readiness`, `liveness` | The readiness of an entry, and `lost` | Readiness not serving with liveness serving is a hold. The two not serving is a loss. |
| `Inference.Generate` | `Engine::call` with the tokens payload | One stream for each request. |
| `Control.Abort` | The cancel of the call | By request id. |
| `Control.GetKvEventSources`, `Control.GetLoad` | The KV events and the load of an entry | Optional. |
| `Encoder.Encode`, the role `ENCODER` | An entry with the role Encode | |
| `Control.LoadLora`, `UnloadLora`, `ListLoras` | The controls of an entry | See the open points. |
| Operations in the server information (new) | The registration of a second entry, with the bytes payload | Not in 0.2.2. The engine declares each route, its model rule and if it keeps state. |
| `Operations.Call` (new) | `Engine::call` with the bytes payload | Not in 0.2.2. One stream of frames in each direction for each exchange or session. |

- **The SDK owns** one gRPC server, the health names, the identity, the checks of each request, one
  terminal event for each stream, the abort list, the drain and the status codes. It has no HTTP
  server.
- **OpenEngine can change.** The additions for this design are in later releases: operations in the
  server information, the call for frames, typed sleep, wake and pause calls, and a lifecycle
  state.
- **The limit.** An engine with a different token protocol uses level 3, or it adds an OpenEngine
  endpoint. An engine with its own HTTP or WebSocket server uses level 2 or level 3, not the call
  for frames.

### 8.1 The call for frames (new)

OpenEngine 0.2.2 has token requests only: one request in, a stream out. No call takes a stream in.
So an SDK engine cannot serve a session such as `/v1/realtime` through the contract.

The design adds one call. It is the image of `Engine::call` with the bytes payload: a head and
frames go in, a head and frames come out. Dynamo does not read the frames.

```proto
// Sketch. Not in OpenEngine 0.2.2.
// The names and the fields are not final.
service Operations {
  // One call for each exchange or session.
  rpc Call(stream Frame) returns (stream Frame);
}

message Frame {
  oneof kind {
    CallHead  head       = 1;  // first, from Dynamo
    ReplyHead reply_head = 2;  // first, from the engine
    string    text       = 3;
    bytes     binary     = 4;
    Close     close      = 5;  // last, each direction
  }
}

message CallHead {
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

- **One stream is one call.** The first message in each direction is a head. Then the frames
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
- The call fits the interface with no conversion: one stream is one `call`.
- Dynamo has this pattern today. The robot-policy plugin ends the WebSocket in the frontend and
  speaks gRPC to its scheduler.

The cost:

- Only a client that speaks OpenEngine can reach an operation of an SDK engine. A plain WebSocket
  tool cannot. The SDK must give a test client.
- OpenEngine gets a part that it does not type. This part must stay small: a head, text and binary
  frames, and a close.
- A call that is published stays in the contract.

## 9. What changes against the code of today

| Today | This design |
|---|---|
| Three engine traits: `LLMEngine`, `RawEngine`, `ActionEngine`. Each one repeats the lifecycle hooks | One connection with the lifecycle, written one time. One serving trait with a payload |
| Two phases: a factory, then `start`. `cleanup` must handle an engine that started in part | One phase: `connect` returns a whole connection or an error |
| Two descriptions: `WorkerConfig` from the factory, `EngineConfig` from `start` | One registration for each entry |
| 17 hooks on `LLMEngine`, most with a default | `call` on the serving trait. Each other function is an optional part of an entry |
| One engine for each address in direct mode | A list of entries for each address |
| The sidecar process stops after a loss. Only the direct host has a loop | The two hosts run the same loop |
| The host does not limit the time of the factory or of `start` | The host gives a time limit, and it cancels `connect` when it stops |
| A configuration that the host rejects is not tried again | The host tries again slowly, because a remote engine can change |
| The token interface is one in, many out. Many in, many out is a separate trait | One method has the two shapes |
| Each typed endpoint of a model has a router for its own request type. A call with a stream in is selected by round robin or at random only | One router path for the two payloads. A byte call is selected by load or by session affinity |
| OpenEngine 0.2.2 has no call with a stream in. It has token requests only | One new OpenEngine call carries frames in the two directions, for the operations of an SDK engine |

The move covers each engine crate (vLLM, SGLang, TensorRT-LLM, LPX, Triton, robot policy), the
mocker example, the Python binding, the two hosts, and the crates of the open pull requests for the
`openai` plugin and TokenSpeed.

## 10. Status and open points

**Status.** This is a design. Nothing was built or run. No review has checked the connection, the
entry, the single serving trait or the router path of a byte call against the source.

**Read in the source, not run.**

- `main` at `ffcb566`: the three engine traits and their hooks
  (`lib/backends/common/src/engine.rs`), and the loop of the direct host with its wait times, its
  factory rule and its path for a rejected configuration (`lib/backends/common/src/direct.rs`).
- A checkout of 9 December (`a1387b1dc3`): the generic router with its path for a stream in and its
  final step (`lib/runtime/src/pipeline/network/egress/push_router.rs`), and the routers of the
  realtime and action sessions (`lib/frontend/discovery/src/watcher.rs`).
- The service list of OpenEngine 0.2.2.

**Settled.**

- The request path has no sidecar. The sidecar host stays for the functions that direct mode cannot
  give an engine.
- One engines file with a version gives the type, the settings and the operations of each group.
- Chat and completions stay typed at the frontend. No typed handler is removed.
- A route that keeps state on one replica uses the session affinity of the router
  (the header `x-dynamo-session-id`).
- A new engine with no service uses an OpenEngine backend SDK.
- An SDK engine serves its own operations through one OpenEngine call for frames. The SDK has no
  HTTP server. An engine with its own server keeps HTTP and WebSocket.
- OpenEngine gets no token call with a stream in.
- The three integration points, each with a version and a capability report.
- TokenSpeed and the encoder role are in scope.

**Open points.**

1. Can the entries change while a connection is open? A LoRA load changes what an engine serves.
   With a fixed list, a change is a new connection, and that cancels the open calls.
2. Can a session binding stay after a short interruption? The host must then know that the same
   engine came back.
3. The hook `is_cleanup_request` of today needs a place.
4. `RawEngine` as a third payload is not examined.
5. The router of today selects among the replicas of one model. For a byte call it needs three
   additions: the candidate entries of the operation as an input, selection by load on the path for
   a stream in, and a rule for a route that names no model.
6. The fields of the call for frames, and the OpenEngine release that adds it. The rules of
   OpenEngine for a new call were not read.
7. The names in the code are working names.

**Limits.**

- An entry with the bytes payload is served by the direct host only.
- The planner in direct mode and authentication between the frontend and an engine are not in this
  design.
