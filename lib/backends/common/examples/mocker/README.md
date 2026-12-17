<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# mocker

The example of an engine plugin. It wraps the `dynamo-mocker` scheduler in an
engine plugin of the connection interface of `dynamo-backend-common`, and runs
it on the sidecar host.

- `src/engine.rs` has the plugin: `MockerPlugin` (`EnginePlugin`),
  `MockerConnection` (`EngineConnection`) and `MockerServing`
  (`Serving<Tokens>`). The engine is in the worker process, so the plugin
  lists `HostKind::Sidecar` only.
- `src/main.rs` makes the plugin and its target from the command line, and
  calls `dynamo_sidecar_common::run`.
- `docker-compose.yml` starts NATS, etcd, the frontend and the mocker backend.

```bash
cargo build -p dynamo-mocker-backend --release
cargo test -p dynamo-mocker-backend
```

See [`docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/mocker/rust-backend.md`](../../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/mocker/rust-backend.md)
for the user guide: the docker compose demo, the build and the options of the
binary, and how the example uses the connection interface.
