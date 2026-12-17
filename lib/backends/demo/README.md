<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Demonstration: one engine plugin on two hosts

`run.sh` runs one engine plugin, the crate `dynamo-sglang`, on the two hosts of the
[design](../DESIGN.md): the sidecar host and the direct host. The plugin code is the same in the
two parts. Only the host changes.

| Part | Processes | Where the host runs |
|---|---|---|
| 1, the sidecar host | Fake SGLang server, `dynamo-sglang-sidecar`, frontend | In the sidecar process |
| 2, the direct host | Fake SGLang server, frontend with `--direct --direct-backend sglang --engine-url` | In the frontend process |

Each step of the script is a check. The script prints `PASS <step>` or `FAIL <step>` for each step
and a summary table at the end.

## What it shows

- **One plugin, two hosts.** The sidecar binary and the frontend link the same crate. Each host
  calls `connect` of the plugin and serves the entry that the connection gives.
- **A request through each host.** The frontend lists the model. A chat completion gives HTTP 200
  with content. On the sidecar host the script also sends a streaming request.
- **The capability report of each host.** Each host writes the event `capability report` to its
  log when it registers a connection. The script saves the event of each host, prints its rows, and
  prints the rows that differ between the two hosts.
- **The loss of the engine on the sidecar host.** The script stops the fake server with SIGKILL.
  The sidecar withdraws the entry, closes the connection, and ends with the exit code 1. The
  frontend lives and does not list the model. Then the script acts as the supervisor: it starts the
  fake server and the sidecar again, and the frontend serves the model again.
- **The loss of the engine on the direct host.** The script stops the fake server with SIGKILL.
  The frontend process stays. Its log says that the engine stopped serving, and the frontend does
  not list the model. Then the script starts the fake server on the same address. The host connects
  again in the same frontend process, and the frontend serves the model again.

## What it does not show

- **No SGLang and no GPU.** The engine is `dynamo-sglang-mocker-server`, a fake SGLang server. It
  implements the gRPC service of SGLang on the CPU. It reads no model weights. The text of an
  answer is not the output of a model.
- **Functions that are not built on this branch.** The capability report gives them with the
  reason `off: not built on this branch`: the frames payload, the JSON payload, the LoRA load on a
  stock vLLM server, and, on the sidecar host, a connection with no entries.
- **Functions that the SGLang entry does not have.** The report gives them as off with the reason:
  hold, pushed KV events, a load source, a canary, controls, and LoRA cards. No step uses them.
- **Functions that the report gives as on and that no step uses.** KV events over ZMQ, the drain
  of the two hosts, and, on the sidecar host, the admission gate and the shared state.
- **A `connect` that fails after the loss.** On the direct host the script starts the fake server
  again before the first wait of the host ends. No step checks a `connect` that fails, or the
  wait before the next `connect`.
- **A loss with an open request.** No request is open when the script stops the fake server.
- **One engine, one entry, one frontend.** There is no disaggregated serving, no check of the
  placement of the router, no cancellation, and no load.
- **No supervisor.** In part 1 the script starts the sidecar again. A real deployment has a
  supervisor for that.
- **No etcd, no NATS, no Kubernetes.** Part 1 uses the file discovery and the TCP request plane.
  Part 2 has no worker process to discover.
- **No measurement.** The times that the script prints are the times of one run.

## What it needs

- Linux with `bash`, `curl`, `setsid` and `ps`.
- A Rust toolchain for `--build`, or the two binaries `dynamo-sglang-sidecar` and
  `dynamo-sglang-mocker-server` in `target/debug` of the repository, or in the directory of
  `--bin-dir`.
- A Python interpreter that imports the Dynamo bindings of this tree (`dynamo._core`) and the
  packages that `dynamo.frontend` needs. The script does not build the bindings.
  [`lib/bindings/python/README.md`](../../bindings/python/README.md) gives the build
  (`maturin develop --uv` in `lib/bindings/python`). The script takes `dynamo.frontend` from
  `components/src` of the repository. At its start the script prints the path of the bindings
  library that the interpreter loads. Make sure that it is the library of this tree.
- A model directory with `config.json`, `tokenizer.json` and `tokenizer_config.json` that has a
  chat template. The three files are sufficient. The served name of the model is the absolute path
  of the directory.
- Free TCP ports. The script finds them at run time. All connections are between processes of one
  machine. They are not all on the loopback address: the sidecar binds its request plane to the
  address of the network interface of the machine, and the ZMQ publishers of the sidecar and of
  the fake server bind to `0.0.0.0`.

The script removes each variable of the caller whose name starts with `DYN_`, `NATS_`, `ETCD_` or
`SGLANG_` before it starts a process. So a setting such as `DYN_LOG` of your shell has no effect
on the run.

## Commands

Run the commands from the root of the repository.

Build the two binaries and run the two parts:

```bash
lib/backends/demo/run.sh --build --model-dir /path/to/model
```

Run with binaries that exist:

```bash
lib/backends/demo/run.sh --model-dir /path/to/model
```

Run one part, and keep the files of the run in a directory of your choice:

```bash
lib/backends/demo/run.sh --model-dir /path/to/model --part sidecar --out /path/to/new/directory
```

| Option | Environment variable | Default | Function |
|---|---|---|---|
| `--model-dir DIR` | `DEMO_MODEL_DIR` | None. It is necessary | The model directory |
| `--part PART` | | `all` | `sidecar`, `direct` or `all` |
| `--out DIR` | | A new temporary directory | The directory for all files of the run. It must be empty or not exist |
| `--bin-dir DIR` | `DEMO_BIN_DIR` | `target/debug` of the repository, or `$CARGO_TARGET_DIR/debug` if that variable is set | The directory of the two binaries |
| `--python PATH` | `PYTHON` | `python3` | The Python interpreter of the frontend |
| `--python-env ARGS` | `DEMO_PYTHON_ENV` | Empty | Arguments of `env` for the frontend process |
| `--build` | | Off | Build the two binaries with cargo first |

`--build` runs this command in the root of the repository, and writes its output to `build.log`:

```bash
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=line-tables-only CARGO_TERM_COLOR=never \
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  cargo build --locked -p dynamo-sglang-sidecar -p dynamo-sglang-mocker
```

`CARGO_INCREMENTAL` and `CARGO_PROFILE_DEV_DEBUG` are not the defaults of cargo. In a tree that
was built with a different debug setting, this command compiles each dependency again and
replaces `target/debug/dynamo-sglang-sidecar`. To keep the settings of your tree, build the two packages
yourself (`cargo build --locked -p dynamo-sglang-sidecar -p dynamo-sglang-mocker`) and run the
script with no `--build`. If the binaries are in a different directory, give `--bin-dir`.

**If your Python needs it**, give the environment of the frontend process with `--python-env`.
The value is a list of arguments of `env`. Two examples:

- A Python of a conda environment that must not see the variable `CONDA_PREFIX`:
  `--python-env "-u CONDA_PREFIX"`.
- A Python that needs a newer C++ runtime library than the one that it loads by default:
  `--python-env "LD_PRELOAD=/path/to/libstdc++.so.6"`.

Each wait of the script has a time limit, in whole seconds. A value that is not a whole number
ends the script with the exit code 2. A wait of a step that reaches its limit gives a `TIME-OUT`
line and a `FAIL`. The limit `DEMO_STOP_TIMEOUT` is different: when a process still runs at that
limit, the script prints a line, sends SIGKILL to its process group and continues. This is not a
`FAIL`, so a `PASS` of each step does not show that each process stops after SIGTERM. The line
`stopped <name> (pid ..)` gives how each process ended.

| Environment variable | Default | The wait |
|---|---|---|
| `DEMO_START_TIMEOUT` | 90 | A process starts, and the frontend lists the model |
| `DEMO_EXIT_TIMEOUT` | 60 | The sidecar ends after the engine stops |
| `DEMO_GONE_TIMEOUT` | 30 | The frontend sees that the engine stopped |
| `DEMO_RECONNECT_TIMEOUT` | 90 | The direct host connects again |
| `DEMO_REQUEST_TIMEOUT` | 30 | One HTTP request |
| `DEMO_STOP_TIMEOUT` | 20 | A process stops after SIGTERM, before SIGKILL |

## The steps

| Step | What the script does and checks |
|---|---|
| S1 | It starts the fake server, the sidecar and the frontend. `GET /v1/models` gives HTTP 200, and the list has the model |
| S2a | `POST /v1/chat/completions` gives HTTP 200, and the message has content |
| S2b | The same request with `"stream": true` gives HTTP 200, chunks with content, and `[DONE]` |
| S3 | The log of the sidecar has the event `capability report` with the host `sidecar` and the engine `sglang`. The script saves the event and prints its rows |
| S4a | SIGKILL to the fake server. The sidecar process ends before the time limit. Its exit code is 1. Its log has the event `Engine lost; shutting down the worker`. The script prints the exit code and the reason |
| S4b | The frontend process runs. `GET /v1/models` gives HTTP 200 and a list without the model. A chat completion gets an HTTP answer that is not 200. The script prints the code |
| S5a | The script starts the fake server and the sidecar again. The log of the new sidecar process has the event `capability report`, and the frontend lists the model |
| S5b | A chat completion gives HTTP 200 with content. The log of the new sidecar process has the event `request completed` |
| D1 | The script starts the fake server and the frontend with `--direct`. The frontend lists the model. A chat completion gives HTTP 200 with content |
| D2a | The log of the frontend has the event `capability report` with the host `direct` and the engine `sglang`. The script saves the event and prints its rows |
| D2b | The script prints the rows that differ between the two reports. The row `connect_again` is `on: by a restart of the process` on the sidecar host and `on: in the process` on the direct host. This step needs the two parts |
| D3a | The log of the frontend has no event `engine stopped serving; removed it from routing`. SIGKILL to the fake server. Then the log has the event. The frontend process runs |
| D3b | `GET /v1/models` gives HTTP 200 and a list without the model. A chat completion gets an HTTP answer that is not 200. The script prints the code |
| D4a | The log of the frontend has one event `serving engine directly`. The script starts the fake server on the same address. Then the log has a second event. The frontend process has the same process id and the same start time as in step D1 |
| D4b | The frontend lists the model. A chat completion gives HTTP 200 with content |

A check that the model is gone first sees that the frontend answers. So a frontend that stopped
does not pass as a model that is gone.

## Expected output

The script ends with the summary table. With `--part all` it has 15 steps:

```text
== Summary ==
  step  result   what
  S1    PASS     sidecar host: the model is in /v1/models of the frontend
  S2a   PASS     sidecar host: a chat completion gives HTTP 200 with content
  S2b   PASS     sidecar host: a streaming chat completion gives HTTP 200 with content
  S3    PASS     sidecar host: the log of the sidecar has the event "capability report"
  S4a   PASS     sidecar host: the engine stops, and the sidecar process ends with exit code 1
  S4b   PASS     sidecar host: the frontend lives, and the model is gone
  S5a   PASS     sidecar host: the engine and the sidecar start again, and the model is back
  S5b   PASS     sidecar host: a chat completion gives HTTP 200 with content
  D1    PASS     direct host: the model is served, a chat completion gives HTTP 200 with content
  D2a   PASS     direct host: the log of the frontend has the event "capability report"
  D2b   PASS     the reports of the two hosts differ in how the host connects again
  D3a   PASS     direct host: the engine stops, the frontend process stays, and its log says that the engine is lost
  D3b   PASS     direct host: the entry is withdrawn (the frontend answers, the model is gone)
  D4a   PASS     direct host: the host connects again with no restart of the frontend
  D4b   PASS     direct host: a chat completion gives HTTP 200 with content
RESULT PASS: 15 of 15 steps
Files of the run: <the directory of the run>
```

`--part sidecar` gives the 8 steps S1 to S5b. `--part direct` gives 6 steps: D1 to D4b without D2b.

Step D2b prints the rows of the capability report that differ between the hosts:

```text
       connect_again   sidecar host: on: by a restart of the process
                       direct host:  on: in the process
       admission_gate  sidecar host: on
                       direct host:  off: the direct host has no admission gate
       no_entries      sidecar host: off: not built on this branch
                       direct host:  off: the direct host rejects a connection with no entries
       drain           sidecar host: on: the grace period
                       direct host:  on: the drain window of the HTTP service
       shared_state    sidecar host: on: for token requests
                       direct host:  off: each frontend has its own
     5 rows differ, 11 rows are equal
```

Lines that change from run to run: the ports, the process ids, the times, and the HTTP code of the
refused request. On the sidecar host the frontend refuses the request with HTTP 503 while the
discovery records of the stopped sidecar are in the discovery directory, and with HTTP 404 after
they expire. On the direct host it refuses the request with HTTP 404.

| Exit code | Meaning |
|---|---|
| 0 | Each step passed |
| 1 | A step failed. The script stops at the first `FAIL`. It prints the reason and the last lines of the log of each process at fault |
| 2 | An option or a prerequisite is not correct. No step ran. The directory of `--out` can then have `build.log` or `python-check.log`: give a new or an empty directory to the next run |
| 130, 143 | The script got SIGINT or SIGTERM |

At the end, and after an error, the script stops each process that it started. Each process is
the leader of its own process group, and the script sends the signal to the group.

## Files of a run

All files of a run are in the directory of `--out`.

| File | Content |
|---|---|
| `summary.txt` | The summary table |
| `commands.txt` | The command line of each process that the script started |
| `capability-report-sidecar.json` | The event `capability report` of the sidecar host, as one JSON line |
| `capability-report-direct.json` | The event `capability report` of the direct host, as one JSON line |
| `sidecar/engine-1.log`, `sidecar/engine-2.log` | Part 1: the fake server, before and after the stop |
| `sidecar/sidecar-1.log`, `sidecar/sidecar-2.log` | Part 1: the sidecar process that ends with the code 1, and the process that the script starts after it |
| `sidecar/frontend.log` | Part 1: the frontend |
| `sidecar/discovery/` | Part 1: the directory of the file discovery |
| `direct/engine-1.log`, `direct/engine-2.log` | Part 2: the fake server, before and after the stop |
| `direct/frontend.log` | Part 2: the frontend, with the two connections |
| `sidecar/http/`, `direct/http/` | The body of each chat request and of its answer. `models.json` has only the last answer of `GET /v1/models` |
| `build.log` | The output of cargo, with `--build` |
| `python-check.log`, `curl-errors.log`, `helper.py` | The errors of the import check of Python, the errors of `curl` while a process starts, and the helper of the script |

The logs of the sidecar and of the frontend are JSON lines. The log of the fake server is text.

A run that passes has lines with the level `ERROR` in these logs:

- `sidecar/sidecar-1.log`: `Engine lost; shutting down the worker`, the loss of step S4a.
- `sidecar/frontend.log` and `direct/frontend.log`: `http response sent` with the status of the
  request that the frontend refuses in step S4b or D3b. For the HTTP 503 of the sidecar host the
  log also has `response failed`.
- `sidecar/frontend.log` and `direct/frontend.log`:
  `monitor_instance_source: The Sender is dropped: channel closed`, from the runtime, when the
  script stops the frontend. On the direct host the same line can also come when the host
  withdraws the entry in step D3a.
