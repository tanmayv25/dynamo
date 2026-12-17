#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Demonstration of the engine connection interface: ONE engine plugin (the crate
# `dynamo-sglang`) on the two hosts, with no change of plugin code between the parts.
#
#   Part 1, the sidecar host:  fake SGLang server <- dynamo-sglang-sidecar <- frontend
#   Part 2, the direct host:   fake SGLang server <- frontend (--direct)
#
# Each step is a check. The script prints "PASS <step>" or "FAIL <step>", ends with a
# non-zero code at the first FAIL, and prints a summary table at the end.
# See README.md in this directory.

set -euo pipefail
# No job control: `setsid` must become the started program, not fork it.
set +m

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# ---------------------------------------------------------------- options

PART="all"
MODEL_DIR="${DEMO_MODEL_DIR:-}"
OUT=""
BIN_DIR="${DEMO_BIN_DIR:-${CARGO_TARGET_DIR:-$REPO_ROOT/target}/debug}"
PYTHON_BIN="${PYTHON:-python3}"
PYTHON_ENV="${DEMO_PYTHON_ENV:-}"
BUILD=0

# Time limits of the waits, in seconds.
START_TIMEOUT="${DEMO_START_TIMEOUT:-90}"         # a process starts, the model is listed
EXIT_TIMEOUT="${DEMO_EXIT_TIMEOUT:-60}"           # the sidecar ends after the engine is lost
GONE_TIMEOUT="${DEMO_GONE_TIMEOUT:-30}"           # the frontend sees the loss
RECONNECT_TIMEOUT="${DEMO_RECONNECT_TIMEOUT:-90}" # the direct host connects again
REQUEST_TIMEOUT="${DEMO_REQUEST_TIMEOUT:-30}"     # one HTTP request
STOP_TIMEOUT="${DEMO_STOP_TIMEOUT:-20}"           # a process stops after SIGTERM

usage() {
  cat <<EOF
Usage: lib/backends/demo/run.sh --model-dir DIR [options]

One engine plugin (dynamo-sglang) on the sidecar host and on the direct host,
against the fake SGLang server. No GPU and no network.

Options:
  --model-dir DIR    Directory of a model with config.json, tokenizer.json and
                     tokenizer_config.json (with a chat template). No weights are read.
                     Environment: DEMO_MODEL_DIR. Required.
  --part PART        sidecar, direct or all. Default: all.
  --out DIR          Directory for all files of the run. It must be empty or not exist.
                     Default: a new temporary directory.
  --bin-dir DIR      Directory with dynamo-sglang-sidecar and dynamo-sglang-mocker-server.
                     Environment: DEMO_BIN_DIR. Default: <repository>/target/debug, or
                     \$CARGO_TARGET_DIR/debug if that variable is set.
  --python PATH      Python interpreter with the Dynamo bindings of this tree.
                     Environment: PYTHON. Default: python3.
  --python-env ARGS  Arguments of env(1) for the frontend process, if your Python needs
                     them. Example: "-u CONDA_PREFIX LD_PRELOAD=/path/to/libstdc++.so.6".
                     Environment: DEMO_PYTHON_ENV.
  --build            Build the two binaries with cargo first.
  -h, --help         Show this text.

Time limits in whole seconds (environment): DEMO_START_TIMEOUT ($START_TIMEOUT),
DEMO_EXIT_TIMEOUT ($EXIT_TIMEOUT), DEMO_GONE_TIMEOUT ($GONE_TIMEOUT),
DEMO_RECONNECT_TIMEOUT ($RECONNECT_TIMEOUT), DEMO_REQUEST_TIMEOUT ($REQUEST_TIMEOUT),
DEMO_STOP_TIMEOUT ($STOP_TIMEOUT).
EOF
}

die() {
  echo "error: $*" >&2
  exit 2
}

need_value() {
  [[ $# -ge 2 ]] || die "option $1 needs a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --part) need_value "$@"; PART="$2"; shift 2 ;;
    --model-dir) need_value "$@"; MODEL_DIR="$2"; shift 2 ;;
    --out) need_value "$@"; OUT="$2"; shift 2 ;;
    --bin-dir) need_value "$@"; BIN_DIR="$2"; shift 2 ;;
    --python) need_value "$@"; PYTHON_BIN="$2"; shift 2 ;;
    --python-env) need_value "$@"; PYTHON_ENV="$2"; shift 2 ;;
    --build) BUILD=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

case "$PART" in
  sidecar | direct | all) ;;
  *) die "--part must be sidecar, direct or all; got '$PART'" ;;
esac

# A time limit is a number of whole seconds: the waits compare it with integer arithmetic.
for limit in DEMO_START_TIMEOUT="$START_TIMEOUT" DEMO_EXIT_TIMEOUT="$EXIT_TIMEOUT" \
  DEMO_GONE_TIMEOUT="$GONE_TIMEOUT" DEMO_RECONNECT_TIMEOUT="$RECONNECT_TIMEOUT" \
  DEMO_REQUEST_TIMEOUT="$REQUEST_TIMEOUT" DEMO_STOP_TIMEOUT="$STOP_TIMEOUT"; do
  [[ "${limit#*=}" =~ ^[0-9]+$ ]] ||
    die "${limit%%=*} must be a number of whole seconds; got '${limit#*=}'"
done

# ---------------------------------------------------------------- checks before the run

for tool in curl setsid ps; do
  command -v "$tool" >/dev/null 2>&1 || die "the command '$tool' is not in PATH"
done
command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "the Python interpreter '$PYTHON_BIN' is not found (--python or \$PYTHON)"

[[ -n "$MODEL_DIR" ]] || die "give the model directory with --model-dir or \$DEMO_MODEL_DIR"
[[ -d "$MODEL_DIR" ]] || die "the model directory does not exist: $MODEL_DIR"
MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
for file in config.json tokenizer.json tokenizer_config.json; do
  [[ -f "$MODEL_DIR/$file" ]] || die "the model directory has no $file: $MODEL_DIR"
done

if [[ -z "$OUT" ]]; then
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/dynamo-engine-demo.XXXXXX")"
else
  mkdir -p "$OUT"
  OUT="$(cd "$OUT" && pwd)"
  [[ -z "$(ls -A "$OUT")" ]] || die "the output directory is not empty: $OUT"
fi

# The engine addresses, the discovery and the planes come from the command lines below,
# not from the environment of the caller.
while IFS= read -r variable; do
  unset "$variable"
done < <(compgen -e | grep -E '^(DYN_|NATS_|ETCD_|SGLANG_)' || true)

# The arguments of env(1) for the frontend process, as words.
PYTHON_ENV_ARGS=()
if [[ -n "$PYTHON_ENV" ]]; then
  read -r -a PYTHON_ENV_ARGS <<<"$PYTHON_ENV"
fi

# The environment of each Dynamo process: no network, JSON lines in the log.
COMMON_ENV=(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= DYN_LOGGING_JSONL=1)

if ((BUILD)); then
  echo "Building dynamo-sglang-sidecar and dynamo-sglang-mocker-server (log: $OUT/build.log)"
  if ! (cd "$REPO_ROOT" && env CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=line-tables-only \
    CARGO_TERM_COLOR=never CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
    cargo build --locked -p dynamo-sglang-sidecar -p dynamo-sglang-mocker) >"$OUT/build.log" 2>&1; then
    tail -n 30 "$OUT/build.log" >&2
    die "the cargo build failed"
  fi
fi

ENGINE_BIN="$BIN_DIR/dynamo-sglang-mocker-server"
SIDECAR_BIN="$BIN_DIR/dynamo-sglang-sidecar"
for binary in "$ENGINE_BIN" "$SIDECAR_BIN"; do
  [[ -x "$binary" ]] || die "binary not found: $binary (build it with --build, or give --bin-dir)"
done

FRONTEND_PYTHONPATH="$REPO_ROOT/components/src${PYTHONPATH:+:$PYTHONPATH}"
# The interpreter must import the bindings and the frontend. BINDINGS_FILE is the bindings
# library that it loads.
if ! BINDINGS_FILE="$(env ${PYTHON_ENV_ARGS[@]+"${PYTHON_ENV_ARGS[@]}"} PYTHONPATH="$FRONTEND_PYTHONPATH" \
  PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" \
  -c 'import dynamo._core, dynamo.frontend; print(dynamo._core.__file__)' \
  2>"$OUT/python-check.log")"; then
  tail -n 20 "$OUT/python-check.log" >&2
  die "'$PYTHON_BIN' cannot import the Dynamo bindings and dynamo.frontend (see README.md: what the demonstration needs)"
fi
BINDINGS_FILE="${BINDINGS_FILE##*$'\n'}"

# ---------------------------------------------------------------- the helper for JSON

HELPER="$OUT/helper.py"
cat >"$HELPER" <<'PYTHON'
"""Helper of the demonstration script: free ports, request bodies, and reads of JSON files."""
import json
import socket
import sys


def events(path, message):
    """The JSON events of a log whose message is `message`. Other lines are skipped."""
    found = []
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("message") == message:
                found.append((line, event))
    return found


def report(path):
    """The capability report event of `path` and its rows, in the order of the report."""
    with open(path, encoding="utf-8") as file:
        event = json.loads(file.read())
    return event, json.loads(event["functions"])


def main():
    command, args = sys.argv[1], sys.argv[2:]
    if command == "free-port":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            print(probe.getsockname()[1])
    elif command == "chat-body":
        body = {
            "model": args[0],
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
        }
        if args[1] == "stream":
            body["stream"] = True
        print(json.dumps(body))
    elif command == "has-model":
        # 0: the list has the model. 1: a list without it. 2: not a model list.
        try:
            with open(args[0], encoding="utf-8") as file:
                names = [model["id"] for model in json.load(file)["data"]]
        except (OSError, ValueError, KeyError, TypeError):
            sys.exit(2)
        sys.exit(0 if args[1] in names else 1)
    elif command == "chat-content":
        with open(args[0], encoding="utf-8") as file:
            answer = json.load(file)
        choice = answer["choices"][0]
        content = choice["message"].get("content") or ""
        if not content:
            sys.exit(1)
        usage = answer.get("usage") or {}
        print(
            f"{len(content)} characters of content, finish_reason {choice.get('finish_reason')}, "
            f"completion_tokens {usage.get('completion_tokens')}"
        )
    elif command == "stream-content":
        chunks, characters, done = 0, 0, False
        with open(args[0], encoding="utf-8", errors="replace") as file:
            for line in file:
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    done = True
                    continue
                for choice in json.loads(data).get("choices") or []:
                    content = (choice.get("delta") or {}).get("content") or ""
                    if content:
                        chunks += 1
                        characters += len(content)
        if chunks == 0 or not done:
            sys.exit(1)
        print(f"{chunks} chunks with content ({characters} characters), then [DONE]")
    elif command == "error-message":
        try:
            with open(args[0], encoding="utf-8") as file:
                text = file.read().strip()
            message = json.loads(text).get("message") if text else None
        except (OSError, ValueError, AttributeError):
            message = None
        print(f'message "{message}"' if message else "no message in the body")
    elif command == "event-count":
        print(len(events(args[0], args[1])))
    elif command == "event-field":
        # The field of the event number `index` (0 is the first, -1 the last).
        found = events(args[0], args[1])
        try:
            print(found[int(args[2])][1][args[3]])
        except (IndexError, KeyError):
            sys.exit(1)
    elif command == "save-event":
        found = events(args[0], args[1])
        try:
            line = found[int(args[2])][0]
        except IndexError:
            sys.exit(1)
        with open(args[3], "w", encoding="utf-8") as file:
            file.write(line + "\n")
    elif command == "report-rows":
        event, rows = report(args[0])
        fields = ("host", "engine", "entry", "payload", "role", "shapes", "endpoint")
        print("     " + ", ".join(f"{field}={event.get(field)}" for field in fields))
        width = max(len(key) for key in rows)
        for key, state in rows.items():
            print(f"       {key:<{width}}  {state}")
    elif command == "report-row":
        _, rows = report(args[0])
        print(rows[args[1]])
    elif command == "report-diff":
        _, sidecar = report(args[0])
        _, direct = report(args[1])
        keys = list(sidecar) + [key for key in direct if key not in sidecar]
        differ = [key for key in keys if sidecar.get(key) != direct.get(key)]
        width = max((len(key) for key in differ), default=0)
        for key in differ:
            print(f"       {key:<{width}}  sidecar host: {sidecar.get(key)}")
            print(f"       {'':<{width}}  direct host:  {direct.get(key)}")
        print(f"     {len(differ)} rows differ, {len(keys) - len(differ)} rows are equal")
    else:
        sys.exit(f"unknown helper command: {command}")


main()
PYTHON

helper() {
  "$PYTHON_BIN" -I "$HELPER" "$@"
}

# ---------------------------------------------------------------- output and steps

STEP_IDS=()
declare -A STEP_WHAT=() STEP_RESULT=()
SUMMARY_PRINTED=0

plan_step() {
  STEP_IDS+=("$1")
  STEP_WHAT[$1]="$2"
  STEP_RESULT[$1]="not run"
}

section() {
  echo
  echo "== $* =="
}

note() {
  echo "     $*"
}

show_tail() {
  local name="$1"
  local log="${PROC_LOG[$name]:-}"
  [[ -n "$log" && -f "$log" ]] || return 0
  echo "     --- the last lines of the log of '$name' ($log) ---"
  tail -n 25 "$log" | cut -c1-600 | sed 's/^/     | /'
}

pass() {
  STEP_RESULT[$1]="PASS"
  echo "PASS $1 ${STEP_WHAT[$1]}"
}

# fail STEP REASON [PROCESS ...]: the processes at fault, whose logs are shown.
fail() {
  local step="$1" reason="$2"
  shift 2
  STEP_RESULT[$step]="FAIL"
  echo "FAIL $step ${STEP_WHAT[$step]}"
  echo "     reason: $reason"
  local name
  for name in "$@"; do
    show_tail "$name"
  done
  exit 1
}

print_summary() {
  ((SUMMARY_PRINTED == 0)) || return 0
  SUMMARY_PRINTED=1
  ((${#STEP_IDS[@]} > 0)) || return 0
  local step passed=0 failed="" result
  {
    echo
    echo "== Summary =="
    printf '  %-4s  %-7s  %s\n' "step" "result" "what"
    for step in "${STEP_IDS[@]}"; do
      result="${STEP_RESULT[$step]}"
      printf '  %-4s  %-7s  %s\n' "$step" "$result" "${STEP_WHAT[$step]}"
      if [[ "$result" == "PASS" ]]; then
        passed=$((passed + 1))
      elif [[ "$result" == "FAIL" ]]; then
        failed="$step"
      fi
    done
    if [[ "$passed" -eq "${#STEP_IDS[@]}" ]]; then
      echo "RESULT PASS: $passed of ${#STEP_IDS[@]} steps"
    elif [[ -n "$failed" ]]; then
      echo "RESULT FAIL: step $failed failed; $passed of ${#STEP_IDS[@]} steps passed"
    else
      echo "RESULT FAIL: the run ended early; $passed of ${#STEP_IDS[@]} steps passed"
    fi
    echo "Files of the run: $OUT"
  } | tee "$OUT/summary.txt"
}

now_ms() {
  date +%s%3N
}

# seconds_since MS: the time since `MS`, as seconds with one decimal.
seconds_since() {
  local elapsed=$(($(now_ms) - $1))
  printf '%d.%d' $((elapsed / 1000)) $(((elapsed % 1000) / 100))
}

# ---------------------------------------------------------------- processes

declare -A PROC_PID=() PROC_LOG=() PROC_STARTED=() PROC_DONE=()

pid_running() {
  local state
  state="$(ps -o stat= -p "$1" 2>/dev/null)" || return 1
  state="${state// /}"
  [[ -n "$state" && "$state" != Z* ]]
}

proc_running() {
  [[ -n "${PROC_PID[$1]:-}" && -z "${PROC_DONE[$1]:-}" ]] && pid_running "${PROC_PID[$1]}"
}

proc_ended() {
  ! proc_running "$1"
}

# start_proc STEP NAME LOG DIRECTORY COMMAND...: start the command as the leader of a new
# session and process group, with its output in LOG.
start_proc() {
  local step="$1" name="$2" log="$3" directory="$4"
  shift 4
  {
    printf '%s:' "$name"
    printf ' %q' "$@"
    printf '\n'
  } >>"$OUT/commands.txt"
  (cd "$directory" && exec setsid "$@") >"$log" 2>&1 </dev/null &
  local pid=$!
  PROC_PID[$name]="$pid"
  PROC_LOG[$name]="$log"
  PROC_DONE[$name]=""
  local group="" attempt
  for attempt in $(seq 1 60); do
    group="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')" || true
    if [[ "$group" == "$pid" ]] || ! pid_running "$pid"; then
      break
    fi
    sleep 0.05
  done
  if ! pid_running "$pid"; then
    fail "$step" "the process '$name' ended at its start" "$name"
  fi
  if [[ "$group" != "$pid" ]]; then
    fail "$step" "the process '$name' (pid $pid) is not the leader of its own process group; run the script with a bash that has no job control" "$name"
  fi
  PROC_STARTED[$name]="$(ps -o lstart= -p "$pid")"
  note "started $name: pid $pid, its own process group, log $log"
}

# finish_proc NAME: SIGKILL to what is left of the process group, then collect the exit
# status of the process into EXIT_STATUS. A process that ended before keeps its status.
finish_proc() {
  local name="$1"
  local pid="${PROC_PID[$name]}"
  kill -KILL -- "-$pid" 2>/dev/null || true
  EXIT_STATUS=0
  wait "$pid" 2>/dev/null || EXIT_STATUS=$?
  PROC_DONE[$name]=1
}

# describe_status STATUS: a wait status as text.
describe_status() {
  if (($1 > 128)); then
    echo "ended by signal $(($1 - 128))"
  else
    echo "exit code $1"
  fi
}

# kill_engine STEP: SIGKILL to the process group of the fake SGLang server.
kill_engine() {
  local step="$1"
  local pid="${PROC_PID[engine]}"
  proc_running engine || fail "$step" "the fake SGLang server does not run before the script stops it" engine
  kill -KILL -- "-$pid"
  finish_proc engine
  note "SIGKILL to the process group of the fake SGLang server (pid $pid): $(describe_status "$EXIT_STATUS")"
}

# Stop every process that the script started and that still runs: SIGTERM to each process
# group, then SIGKILL after STOP_TIMEOUT.
stop_all() {
  local name pid stopping=() deadline
  for name in frontend sidecar engine; do
    [[ -n "${PROC_PID[$name]:-}" && -z "${PROC_DONE[$name]:-}" ]] || continue
    pid="${PROC_PID[$name]}"
    if pid_running "$pid"; then
      stopping+=("$name")
      kill -TERM -- "-$pid" 2>/dev/null || true
    else
      finish_proc "$name"
      note "$name (pid $pid) ended before the stop: $(describe_status "$EXIT_STATUS")"
    fi
  done
  ((${#stopping[@]} > 0)) || return 0
  deadline=$(($(now_ms) + STOP_TIMEOUT * 1000))
  for name in "${stopping[@]}"; do
    pid="${PROC_PID[$name]}"
    while pid_running "$pid" && (($(now_ms) < deadline)); do
      sleep 0.1
    done
    if pid_running "$pid"; then
      note "$name (pid $pid) still runs $STOP_TIMEOUT s after SIGTERM: SIGKILL"
    fi
    finish_proc "$name"
    note "stopped $name (pid $pid): $(describe_status "$EXIT_STATUS")"
  done
}

on_exit() {
  local code=$?
  # A second SIGINT or SIGTERM must not end the script before it stopped each process.
  trap - EXIT
  trap '' INT TERM
  set +e
  if [[ -n "${OUT:-}" && -d "${OUT:-}" ]]; then
    stop_all
    print_summary
  fi
  exit "$code"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# wait_for SECONDS WHAT "PROCESS ..." COMMAND...: run COMMAND until it succeeds. Fails with
# a message at the time limit, or when one of the named processes ends (WAIT_FAULT names it).
wait_for() {
  local limit="$1" what="$2" watch="$3"
  shift 3
  local start name
  start="$(now_ms)"
  WAIT_FAULT=""
  while true; do
    if "$@"; then
      WAIT_SECONDS="$(seconds_since "$start")"
      return 0
    fi
    for name in $watch; do
      if ! proc_running "$name"; then
        note "the process '$name' ended while the script waited for: $what"
        WAIT_FAULT="$name"
        return 1
      fi
    done
    if (($(now_ms) - start >= limit * 1000)); then
      note "TIME-OUT after $limit s: $what"
      return 1
    fi
    sleep 0.2
  done
}

port_open() {
  (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null
}

log_has_events() {
  local count
  count="$(helper event-count "$1" "$2")" || return 1
  [[ "$count" -ge "$3" ]]
}

# events_before STEP LOG MESSAGE EXPECTED: the log must have exactly EXPECTED events with
# MESSAGE before the script acts. Then an event that comes after the action is a new one.
events_before() {
  local step="$1" log="$2" message="$3" expected="$4" count
  count="$(helper event-count "$log" "$message")" ||
    fail "$step" "the script cannot read the log $log" frontend
  [[ "$count" -eq "$expected" ]] ||
    fail "$step" "the log has $count events \"$message\" before the script acts, not $expected" frontend
}

# ---------------------------------------------------------------- HTTP

# The state of one part: the address of the fake server, the URL of the frontend, the
# directory of the part.
ENGINE_ADDRESS=""
FRONTEND_URL=""
PART_DIR=""

http_code() {
  # http_code OUTPUT_FILE CURL_ARGUMENTS...: prints the HTTP code, 000 with no answer.
  local output="$1"
  shift
  curl -sS --noproxy '*' --max-time "$REQUEST_TIMEOUT" -o "$output" -w '%{http_code}' "$@" \
    2>>"$OUT/curl-errors.log" || true
}

# 0: the frontend answers and the list has the model. 1: it answers, the model is not in
# the list. 2: no HTTP 200. MODELS_CODE is the HTTP code.
model_state() {
  MODELS_CODE="$(http_code "$PART_DIR/http/models.json" "$FRONTEND_URL/v1/models")"
  [[ "$MODELS_CODE" == "200" ]] || return 2
  helper has-model "$PART_DIR/http/models.json" "$MODEL_DIR"
}

model_listed() {
  model_state
}

model_gone() {
  local state=0
  model_state || state=$?
  [[ "$state" -eq 1 ]]
}

# chat NAME [stream]: one chat completion. The answer goes to http/NAME; CHAT_CODE is the
# HTTP code.
chat() {
  local name="$1" mode="${2:-unary}"
  helper chat-body "$MODEL_DIR" "$mode" >"$PART_DIR/http/$name.request.json"
  CHAT_CODE="$(http_code "$PART_DIR/http/$name" -N -H 'Content-Type: application/json' \
    --data-binary "@$PART_DIR/http/$name.request.json" "$FRONTEND_URL/v1/chat/completions")"
}

# served STEP NAME PROCESS...: a chat completion must give HTTP 200 with content.
served() {
  local step="$1" name="$2" summary
  shift 2
  chat "$name.json"
  if [[ "$CHAT_CODE" != "200" ]]; then
    fail "$step" "POST /v1/chat/completions gives HTTP $CHAT_CODE: $(head -c 300 "$PART_DIR/http/$name.json" 2>/dev/null)" "$@"
  fi
  summary="$(helper chat-content "$PART_DIR/http/$name.json")" ||
    fail "$step" "HTTP 200, but the answer has no content: $(head -c 300 "$PART_DIR/http/$name.json")" "$@"
  note "POST /v1/chat/completions: HTTP 200, $summary"
}

# refused STEP NAME: the frontend must answer a chat completion, and not with HTTP 200.
refused() {
  local step="$1" name="$2"
  chat "$name.json"
  note "POST /v1/chat/completions: HTTP $CHAT_CODE, $(helper error-message "$PART_DIR/http/$name.json")"
  if [[ "$CHAT_CODE" == "000" ]]; then
    fail "$step" "the frontend does not answer the request" frontend
  fi
  if [[ "$CHAT_CODE" == "200" ]]; then
    fail "$step" "the frontend serves the model after the engine was lost" frontend
  fi
}

# gone STEP: the living frontend must answer /v1/models with a list without the model.
gone() {
  local step="$1"
  proc_running frontend || fail "$step" "the frontend process ended" frontend
  if ! wait_for "$GONE_TIMEOUT" "GET /v1/models gives HTTP 200 and a list without the model" \
    "frontend" model_gone; then
    if [[ "$MODELS_CODE" == "200" ]]; then
      fail "$step" "the model is still in /v1/models" frontend
    fi
    fail "$step" "the frontend does not answer GET /v1/models (HTTP $MODELS_CODE)" frontend
  fi
  note "GET /v1/models: HTTP 200, the model is not in the list"
}

# ---------------------------------------------------------------- the processes of the demonstration

start_engine() {
  local step="$1" log="$2"
  start_proc "$step" engine "$log" "$PART_DIR" env NO_COLOR=1 "$ENGINE_BIN" \
    --listen "$ENGINE_ADDRESS" --model "$MODEL_DIR"
  wait_for "$START_TIMEOUT" "the fake SGLang server listens on $ENGINE_ADDRESS" "engine" \
    port_open "${ENGINE_ADDRESS%:*}" "${ENGINE_ADDRESS#*:}" ||
    fail "$step" "the fake SGLang server does not listen on $ENGINE_ADDRESS" engine
}

start_sidecar() {
  local step="$1" log="$2"
  start_proc "$step" sidecar "$log" "$PART_DIR" env "${COMMON_ENV[@]}" \
    DYN_FILE_KV="$PART_DIR/discovery" "$SIDECAR_BIN" \
    --grpc-endpoint "$ENGINE_ADDRESS" --namespace demo \
    --discovery-backend file --request-plane tcp --response-plane tcp --event-plane zmq
}

# start_frontend STEP LOG ARGUMENTS...: `python -m dynamo.frontend` from components/src.
# FRONTEND_ENV has the environment variables that only one part sets.
FRONTEND_ENV=()
start_frontend() {
  local step="$1" log="$2"
  shift 2
  start_proc "$step" frontend "$log" "$PART_DIR" env ${PYTHON_ENV_ARGS[@]+"${PYTHON_ENV_ARGS[@]}"} \
    "${COMMON_ENV[@]}" ${FRONTEND_ENV[@]+"${FRONTEND_ENV[@]}"} PYTHONPATH="$FRONTEND_PYTHONPATH" \
    PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" -m dynamo.frontend \
    --http-host 127.0.0.1 --http-port "${FRONTEND_URL##*:}" --namespace demo \
    --request-plane tcp --response-plane tcp "$@"
}

# begin_part NAME: a directory and two free ports for one part.
begin_part() {
  PART_DIR="$OUT/$1"
  mkdir -p "$PART_DIR/http"
  ENGINE_ADDRESS="127.0.0.1:$(helper free-port)"
  FRONTEND_URL="http://127.0.0.1:$(helper free-port)"
  note "fake SGLang server: $ENGINE_ADDRESS, frontend: $FRONTEND_URL"
}

# capability_report STEP PROCESS HOST FILE: the first "capability report" event of the log
# of PROCESS goes to FILE; its host must be HOST and its engine sglang.
capability_report() {
  local step="$1" name="$2" host="$3" file="$4"
  local log="${PROC_LOG[$name]}" value
  helper save-event "$log" "capability report" 0 "$file" ||
    fail "$step" "the log of '$name' has no event \"capability report\"" "$name"
  value="$(helper event-field "$log" "capability report" 0 host)" || value=""
  [[ "$value" == "$host" ]] || fail "$step" "the report names the host '$value', not '$host'" "$name"
  value="$(helper event-field "$log" "capability report" 0 engine)" || value=""
  [[ "$value" == "sglang" ]] || fail "$step" "the report names the engine '$value', not 'sglang'" "$name"
  note "saved: $file"
  helper report-rows "$file"
}

# ---------------------------------------------------------------- part 1: the sidecar host

SIDECAR_REPORT="$OUT/capability-report-sidecar.json"
DIRECT_REPORT="$OUT/capability-report-direct.json"

plan_sidecar_part() {
  plan_step S1 "sidecar host: the model is in /v1/models of the frontend"
  plan_step S2a "sidecar host: a chat completion gives HTTP 200 with content"
  plan_step S2b "sidecar host: a streaming chat completion gives HTTP 200 with content"
  plan_step S3 "sidecar host: the log of the sidecar has the event \"capability report\""
  plan_step S4a "sidecar host: the engine stops, and the sidecar process ends with exit code 1"
  plan_step S4b "sidecar host: the frontend lives, and the model is gone"
  plan_step S5a "sidecar host: the engine and the sidecar start again, and the model is back"
  plan_step S5b "sidecar host: a chat completion gives HTTP 200 with content"
}

run_sidecar_part() {
  section "Part 1: the sidecar host (fake SGLang server <- dynamo-sglang-sidecar <- frontend)"
  begin_part sidecar

  start_engine S1 "$PART_DIR/engine-1.log"
  start_sidecar S1 "$PART_DIR/sidecar-1.log"
  FRONTEND_ENV=(DYN_FILE_KV="$PART_DIR/discovery")
  start_frontend S1 "$PART_DIR/frontend.log" --discovery-backend file --event-plane zmq
  wait_for "$START_TIMEOUT" "the frontend lists the model" "engine sidecar frontend" model_listed ||
    fail S1 "the model is not in /v1/models (HTTP ${MODELS_CODE:-000})" ${WAIT_FAULT:-sidecar frontend}
  note "GET /v1/models: HTTP 200, the list has the model '$MODEL_DIR' (after $WAIT_SECONDS s)"
  pass S1

  served S2a chat-1 frontend sidecar
  pass S2a

  local summary
  chat chat-stream.txt stream
  [[ "$CHAT_CODE" == "200" ]] ||
    fail S2b "the streaming request gives HTTP $CHAT_CODE: $(head -c 300 "$PART_DIR/http/chat-stream.txt" 2>/dev/null)" frontend sidecar
  summary="$(helper stream-content "$PART_DIR/http/chat-stream.txt")" ||
    fail S2b "HTTP 200, but the stream has no content chunk or no [DONE]" frontend sidecar
  note "POST /v1/chat/completions (stream): HTTP 200, $summary"
  pass S2b

  capability_report S3 sidecar sidecar "$SIDECAR_REPORT"
  pass S3

  local sidecar_pid="${PROC_PID[sidecar]}" start reason
  proc_running sidecar || fail S4a "the sidecar process does not run before the engine stops" sidecar
  start="$(now_ms)"
  kill_engine S4a
  wait_for "$EXIT_TIMEOUT" "the sidecar process ends" "" proc_ended sidecar ||
    fail S4a "the sidecar process still runs $EXIT_TIMEOUT s after the engine stopped" sidecar
  finish_proc sidecar
  note "the sidecar process (pid $sidecar_pid) ended $(seconds_since "$start") s after the engine stopped: exit code $EXIT_STATUS"
  [[ "$EXIT_STATUS" -eq 1 ]] || fail S4a "the exit code of the sidecar is $EXIT_STATUS, not 1" sidecar
  reason="$(helper event-field "${PROC_LOG[sidecar]}" "Engine lost; shutting down the worker" 0 error)" ||
    fail S4a "the log of the sidecar has no event \"Engine lost; shutting down the worker\"" sidecar
  note "log line with the reason: ERROR \"Engine lost; shutting down the worker\""
  note "  error=\"$reason\""
  note "last line of its output: $(grep '^Error: ' "${PROC_LOG[sidecar]}" | tail -n 1 || true)"
  pass S4a

  gone S4b
  refused S4b chat-gone
  note "the frontend process is alive: pid ${PROC_PID[frontend]}"
  pass S4b

  note "the script acts as the supervisor: it starts the fake SGLang server and the sidecar again"
  start_engine S5a "$PART_DIR/engine-2.log"
  start_sidecar S5a "$PART_DIR/sidecar-2.log"
  wait_for "$START_TIMEOUT" "the second sidecar process connects to the engine" "engine sidecar" \
    log_has_events "${PROC_LOG[sidecar]}" "capability report" 1 ||
    fail S5a "the log of the second sidecar process has no event \"capability report\"" ${WAIT_FAULT:-sidecar}
  note "the second sidecar process (pid ${PROC_PID[sidecar]}) connected: its log has the event \"capability report\""
  wait_for "$START_TIMEOUT" "the frontend lists the model again" "engine sidecar frontend" model_listed ||
    fail S5a "the model is not back in /v1/models (HTTP ${MODELS_CODE:-000})" ${WAIT_FAULT:-sidecar frontend}
  note "GET /v1/models: HTTP 200, the list has the model (after $WAIT_SECONDS s)"
  pass S5a

  served S5b chat-2 frontend sidecar
  wait_for 10 "the log of the second sidecar process has the request" "sidecar" \
    log_has_events "${PROC_LOG[sidecar]}" "request completed" 1 ||
    fail S5b "the log of the second sidecar process has no event \"request completed\"" sidecar
  note "the second sidecar process (pid ${PROC_PID[sidecar]}) served it: its log has the event \"request completed\""
  pass S5b

  stop_all
}

# ---------------------------------------------------------------- part 2: the direct host

plan_direct_part() {
  plan_step D1 "direct host: the model is served, a chat completion gives HTTP 200 with content"
  plan_step D2a "direct host: the log of the frontend has the event \"capability report\""
  if [[ "$PART" == "all" ]]; then
    plan_step D2b "the reports of the two hosts differ in how the host connects again"
  fi
  plan_step D3a "direct host: the engine stops, the frontend process stays, and its log says that the engine is lost"
  plan_step D3b "direct host: the entry is withdrawn (the frontend answers, the model is gone)"
  plan_step D4a "direct host: the host connects again with no restart of the frontend"
  plan_step D4b "direct host: a chat completion gives HTTP 200 with content"
}

run_direct_part() {
  section "Part 2: the direct host (fake SGLang server <- frontend with --direct)"
  begin_part direct

  start_engine D1 "$PART_DIR/engine-1.log"
  FRONTEND_ENV=()
  start_frontend D1 "$PART_DIR/frontend.log" --direct --direct-backend sglang --engine-url "$ENGINE_ADDRESS"
  wait_for "$START_TIMEOUT" "the frontend lists the model" "engine frontend" model_listed ||
    fail D1 "the model is not in /v1/models (HTTP ${MODELS_CODE:-000})" ${WAIT_FAULT:-frontend}
  note "GET /v1/models: HTTP 200, the list has the model '$MODEL_DIR' (after $WAIT_SECONDS s)"
  served D1 chat-1 frontend engine
  pass D1

  local frontend_log="${PROC_LOG[frontend]}"
  capability_report D2a frontend direct "$DIRECT_REPORT"
  pass D2a

  if [[ "$PART" == "all" ]]; then
    local sidecar_row direct_row
    note "rows of the report that differ between the hosts:"
    helper report-diff "$SIDECAR_REPORT" "$DIRECT_REPORT"
    sidecar_row="$(helper report-row "$SIDECAR_REPORT" connect_again)" || sidecar_row=""
    direct_row="$(helper report-row "$DIRECT_REPORT" connect_again)" || direct_row=""
    [[ "$sidecar_row" == "on: by a restart of the process" && "$direct_row" == "on: in the process" ]] ||
      fail D2b "the row connect_again is '$sidecar_row' on the sidecar host and '$direct_row' on the direct host" frontend
    pass D2b
  else
    note "the report of the sidecar host is not in this run; --part all compares the two reports"
  fi

  local frontend_pid="${PROC_PID[frontend]}" frontend_started="${PROC_STARTED[frontend]}" start reason
  proc_running frontend || fail D3a "the frontend process does not run before the engine stops" frontend
  events_before D3a "$frontend_log" "engine stopped serving; removed it from routing" 0
  start="$(now_ms)"
  kill_engine D3a
  wait_for "$GONE_TIMEOUT" "the log of the frontend says that the engine is lost" "frontend" \
    log_has_events "$frontend_log" "engine stopped serving; removed it from routing" 1 ||
    fail D3a "the log of the frontend has no event \"engine stopped serving; removed it from routing\"" frontend
  reason="$(helper event-field "$frontend_log" "engine stopped serving; removed it from routing" -1 reason)" || reason=""
  note "log line, $(seconds_since "$start") s after the engine stopped: WARN \"engine stopped serving; removed it from routing\""
  note "  reason=\"$reason\""
  proc_running frontend || fail D3a "the frontend process ended" frontend
  note "the frontend process is alive: pid $frontend_pid"
  pass D3a

  gone D3b
  refused D3b chat-gone
  pass D3b

  note "the fake SGLang server starts again on the same address, $ENGINE_ADDRESS"
  events_before D4a "$frontend_log" "serving engine directly" 1
  start="$(now_ms)"
  start_engine D4a "$PART_DIR/engine-2.log"
  wait_for "$RECONNECT_TIMEOUT" "a second event \"serving engine directly\" in the log of the frontend" \
    "engine frontend" log_has_events "$frontend_log" "serving engine directly" 2 ||
    fail D4a "the direct host did not connect again" ${WAIT_FAULT:-frontend}
  note "the log of the frontend has a second connect, $(seconds_since "$start") s after the engine started:"
  note "  \"serving engine directly\" at $(helper event-field "$frontend_log" "serving engine directly" 0 time) and at $(helper event-field "$frontend_log" "serving engine directly" -1 time)"
  note "  events \"capability report\": $(helper event-count "$frontend_log" "capability report")"
  proc_running frontend || fail D4a "the frontend process ended" frontend
  [[ "${PROC_PID[frontend]}" == "$frontend_pid" && "$(ps -o lstart= -p "$frontend_pid")" == "$frontend_started" ]] ||
    fail D4a "the frontend process is not the process of step D1" frontend
  note "no restart of the frontend: the same process, pid $frontend_pid, started $frontend_started"
  pass D4a

  wait_for "$START_TIMEOUT" "the frontend lists the model again" "engine frontend" model_listed ||
    fail D4b "the model is not back in /v1/models (HTTP ${MODELS_CODE:-000})" ${WAIT_FAULT:-frontend}
  note "GET /v1/models: HTTP 200, the list has the model (after $WAIT_SECONDS s)"
  served D4b chat-2 frontend engine
  pass D4b

  stop_all
}

# ---------------------------------------------------------------- the run

echo "Demonstration: one engine plugin (dynamo-sglang) on the sidecar host and on the direct host"
note "repository:  $REPO_ROOT"
note "binaries:    $BIN_DIR"
note "python:      $PYTHON_BIN${PYTHON_ENV:+ (env: $PYTHON_ENV)}"
note "bindings:    $BINDINGS_FILE"
note "model:       $MODEL_DIR"
note "files:       $OUT"
note "part:        $PART"

[[ "$PART" == "direct" ]] || plan_sidecar_part
[[ "$PART" == "sidecar" ]] || plan_direct_part

[[ "$PART" == "direct" ]] || run_sidecar_part
[[ "$PART" == "sidecar" ]] || run_direct_part

print_summary
