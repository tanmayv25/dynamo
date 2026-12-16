# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""E2E coverage for native-gRPC sidecar launch scripts."""

import importlib.util
import json
import os
import pathlib
from dataclasses import dataclass, field, replace

import pytest
from huggingface_hub import snapshot_download

from tests.router.helper import generate_random_suffix
from tests.serve.common import WORKSPACE_DIR, run_serve_deployment
from tests.utils.constants import DynamoPortRange
from tests.utils.engine_metrics import EngineMetrics, SGLangMetricsChecker
from tests.utils.engine_process import EngineConfig
from tests.utils.gpu_args import map_cuda_visible_devices
from tests.utils.output_paths import resolve_test_output_path
from tests.utils.payload_builder import (
    chat_logprobs_and_structured_output_payloads,
    disaggregated_kv_routing_payload,
    disaggregated_token_count_payload,
    engine_failure_payload,
    forced_tool_call_payloads,
    http_cancellation_payloads,
    kv_routing_payload,
    reasoning_payloads,
    sglang_generate_cancellation_payloads,
    structured_output_payloads,
)
from tests.utils.payloads import (
    EncoderImagePayload,
    KvTransferPayload,
    OmittedMaxTokensChatPayload,
)
from tests.utils.port_utils import allocate_contiguous_ports, deallocate_ports

sglang_sidecar_dir = os.environ.get("SGLANG_SIDECAR_DIR") or os.path.join(
    WORKSPACE_DIR, "lib/sidecar/sglang"
)


def _sglang_reports_node_listeners() -> bool:
    """Does the installed SGLang report `DeploymentInfo.node_listeners`?

    The SGLang sidecar needs that table to serve DP>1 (sgl-project/sglang#46637).
    This reads the package without importing it, so the DP>1 case runs once the
    pinned image has the field.
    """
    spec = importlib.util.find_spec("sglang")
    locations = getattr(spec, "submodule_search_locations", None) if spec else None
    for root in locations or ():
        api_types = pathlib.Path(root) / "api" / "v1" / "api_types.py"
        if api_types.is_file() and "node_listeners" in api_types.read_text():
            return True
    return False


CANCELLATION_MAX_TOKENS = 2048
CANCELLATION_CONTEXT_LEN = 4096
# Disaggregated configs run two engines on one GPU with a 2048-token context.
DISAGGREGATED_CANCELLATION_MAX_TOKENS = 1024


def _aggregated_payloads(metrics: EngineMetrics):
    return [
        *chat_logprobs_and_structured_output_payloads(),
        *structured_output_payloads(),
        *forced_tool_call_payloads(),
        *http_cancellation_payloads(metrics, max_tokens=CANCELLATION_MAX_TOKENS),
    ]


def _disaggregated_payloads(
    *,
    prefill_metrics: EngineMetrics,
    decode_metrics: EngineMetrics,
    transfer_metrics: EngineMetrics,
):
    transfer = disaggregated_token_count_payload()
    return [
        disaggregated_token_count_payload(),
        KvTransferPayload(
            body=transfer.body,
            expected_response=[],
            expected_log=[],
            expected_finish_reason=transfer.expected_finish_reason,
            expected_completion_tokens=transfer.expected_completion_tokens,
            prefill_metrics=prefill_metrics,
            decode_metrics=decode_metrics,
            transfer_metrics=transfer_metrics,
        ),
        # Cancel mid-decode: decode stops early and the deployment recovers.
        *http_cancellation_payloads(
            decode_metrics, max_tokens=DISAGGREGATED_CANCELLATION_MAX_TOKENS
        ),
    ]


KV_ROUTING_BLOCK_SIZE = 64
KV_ROUTING_ENV = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONHASHSEED": "0",
    "DYN_COMPONENT": "backend",
    "DYN_ENDPOINT": "generate",
    "DYN_ROUTER_USE_KV_EVENTS": "true",
    "DYN_ROUTER_MODE": "kv",
    "DYN_ROUTER_TEMPERATURE": "0",
    "DYN_ROUTER_MIN_INITIAL_WORKERS": "2",
    "DYN_REQUEST_PLANE": "tcp",
    "MAX_MODEL_LEN": "2048",
    "SGLANG_PAGE_SIZE": str(KV_ROUTING_BLOCK_SIZE),
}
# Two-worker configs end by killing one engine mid-stream: the frontend must
# migrate the request and the launcher must keep the other worker running.
MIGRATION_ENV = {
    **KV_ROUTING_ENV,
    "DYN_MIGRATION_LIMIT": "3",
    "DYN_LAUNCH_WAIT_ALL": "1",
}
SGLANG_KV_ROUTING_ARGS = [
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--cuda-graph-backend-prefill",
    "disabled",
]


def _engine_metrics(
    checker: type[EngineMetrics], count: int
) -> tuple[EngineMetrics, ...]:
    return tuple(
        checker(port_env=f"DYN_ENGINE_HTTP_PORT{index}")
        for index in range(1, count + 1)
    )


@dataclass
class SidecarConfig(EngineConfig):
    """Engine config plus the GPU and port variables its launch script reads."""

    # Variable name -> logical GPU indices, mapped through CUDA_VISIBLE_DEVICES.
    gpu_env: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # Variable name -> (block size, range); set to the first port of a reserved block.
    port_env: dict[str, tuple[int, DynamoPortRange]] = field(default_factory=dict)
    # Upload the test LoRA adapter to MinIO before launch.
    needs_minio_lora: bool = False
    engine_args: dict | None = None
    chat_template: str | None = None
    payload_fixture: str | None = None


def _on_first_gpu(*names: str) -> dict[str, tuple[int, ...]]:
    return {name: (0,) for name in names}


# Sequential stage only: no profiled_vram_gib mark yet, since actual peak VRAM
# has not been profiled for the sidecar launch path. Add one once measured, to
# admit these into the parallel stage alongside the equivalent dynamo.{backend}
# scenarios in tests/serve/test_{vllm,sglang,trtllm}.py.
sidecar_configs = {
    "sglang_aggregated": SidecarConfig(
        name="sglang_aggregated",
        directory=sglang_sidecar_dir,
        script_name="agg.sh",
        script_args=[
            "--enable-metrics",
            "--decode-log-interval",
            "1",
            "--reasoning-parser",
            "qwen3",
        ],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.gpu_1,
            pytest.mark.timeout(780),
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        env={
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_SGLANG_ENABLE_GENERATE": "1",
            "MAX_MODEL_LEN": str(CANCELLATION_CONTEXT_LEN),
            "DYN_TOOL_CALL_PARSER": "hermes",
            "DYN_REASONING_PARSER": "qwen3",
        },
        request_payloads=[
            *_aggregated_payloads(
                SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            ),
            *reasoning_payloads(),
            *sglang_generate_cancellation_payloads(
                SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
                max_tokens=CANCELLATION_MAX_TOKENS,
            ),
            OmittedMaxTokensChatPayload(
                body={
                    "messages": [{"role": "user", "content": "Tell me about rivers."}],
                    "ignore_eos": True,
                },
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "sglang_disaggregated": SidecarConfig(
        name="sglang_disaggregated",
        directory=sglang_sidecar_dir,
        script_name="disagg.sh",
        gpu_env=_on_first_gpu("SGLANG_PREFILL_GPU", "SGLANG_DECODE_GPU"),
        script_args=[
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--enable-metrics",
            "--decode-log-interval",
            "1",
        ],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=2,
        env={
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            "MAX_MODEL_LEN": "2048",
        },
        request_payloads=_disaggregated_payloads(
            prefill_metrics=SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            decode_metrics=SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT2"),
            transfer_metrics=SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
        ),
    ),
    "sglang_kv_router": SidecarConfig(
        name="sglang_kv_router",
        directory=sglang_sidecar_dir,
        script_name="agg_kv_router.sh",
        gpu_env=_on_first_gpu("SGLANG_WORKER1_GPU", "SGLANG_WORKER2_GPU"),
        script_args=[*SGLANG_KV_ROUTING_ARGS],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=2,
        env=MIGRATION_ENV,
        request_payloads=[
            kv_routing_payload((1, 2), block_size=KV_ROUTING_BLOCK_SIZE),
            engine_failure_payload((1, 2)),
        ],
    ),
    "sglang_disaggregated_kv_router": SidecarConfig(
        name="sglang_disaggregated_kv_router",
        directory=sglang_sidecar_dir,
        script_name="disagg_kv_router.sh",
        gpu_env=_on_first_gpu(
            "SGLANG_PREFILL1_GPU",
            "SGLANG_PREFILL2_GPU",
            "SGLANG_DECODE1_GPU",
            "SGLANG_DECODE2_GPU",
        ),
        script_args=[*SGLANG_KV_ROUTING_ARGS, "--enable-metrics"],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=4,
        env=MIGRATION_ENV,
        # disagg_kv_router.sh launches prefill as workers 1-2 and decode as workers 3-4.
        request_payloads=[
            disaggregated_kv_routing_payload(
                (1, 2), _engine_metrics(SGLangMetricsChecker, 4)
            ),
            engine_failure_payload((3, 4)),
        ],
    ),
    "sglang_dep_kv_router": SidecarConfig(
        name="sglang_dep_kv_router",
        directory=sglang_sidecar_dir,
        script_name="dep_kv_router.sh",
        gpu_env={"CUDA_VISIBLE_DEVICES": (0, 1)},
        # DP attention also uses the ports after its distributed-init port.
        port_env={
            "DYN_DIST_INIT_PORT1": (9, DynamoPortRange.SERVE),
            "DYN_NCCL_PORT1": (1, DynamoPortRange.NCCL),
        },
        script_args=[
            *SGLANG_KV_ROUTING_ARGS,
            "--attention-backend",
            "triton",
            "--moe-runner-backend",
            "triton",
            "--moe-a2a-backend",
            "none",
        ],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.router,
            pytest.mark.gpu_2,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
            pytest.mark.skipif(
                not _sglang_reports_node_listeners(),
                reason="the installed SGLang does not report "
                "DeploymentInfo.node_listeners, which the sidecar needs for DP>1",
            ),
        ],
        model="silence09/DeepSeek-R1-Small-2layers",
        health_check_workers=True,
        health_check_worker_count=1,
        env={
            **KV_ROUTING_ENV,
            "DYN_ROUTER_MIN_INITIAL_WORKERS": "1",
            # Remove after pinning https://github.com/sgl-project/sglang/pull/35347 and DEP passes on SM86 without it.
            "SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK": "1",
        },
        request_payloads=[
            kv_routing_payload((1,), block_size=KV_ROUTING_BLOCK_SIZE, dp_ranks=(0, 1))
        ],
    ),
}


sidecar_test_params = []
for name, config in sidecar_configs.items():
    marks = list(config.marks)
    if not any(mark.name == "model" for mark in marks):
        marks.append(pytest.mark.model(config.model))
    sidecar_test_params.append(
        pytest.param(
            name,
            config.env.get("DYN_DISCOVERY_BACKEND", "etcd"),
            config.env.get("DYN_REQUEST_PLANE", "nats"),
            config.env.get("DYN_EVENT_PLANE"),
            marks=marks,
        )
    )


@pytest.fixture
def sidecar_config_test(request, monkeypatch, discovery_backend):
    original = sidecar_configs[request.param]
    config = replace(original, env=dict(original.env))
    model_mark = request.node.get_closest_marker("model")
    if revision := model_mark.kwargs.get("revision"):
        request.getfixturevalue("predownload_models")
        config.model = snapshot_download(
            config.model, revision=revision, local_files_only=True
        )
    if config.engine_args is not None or config.chat_template is not None:
        tmp_path = request.getfixturevalue("tmp_path")
        if config.engine_args is not None:
            ports = request.getfixturevalue("dynamo_dynamic_ports")
            engine_args = tmp_path / "engine.json"
            engine_args.write_text(
                json.dumps(config.engine_args).replace(
                    "{kv_event_port}", str(ports.kv_event_ports[0])
                )
            )
            config.env["AGG_ENGINE_ARGS"] = str(engine_args)
        if config.chat_template is not None:
            template = tmp_path / "chat.jinja"
            template.write_text(config.chat_template)
            config.env["DYN_CUSTOM_JINJA_TEMPLATE"] = str(template)
    if config.payload_fixture:
        config.request_payloads = [request.getfixturevalue(config.payload_fixture)]
    if isinstance(config.request_payloads[0], EncoderImagePayload):
        tmp_path = request.getfixturevalue("tmp_path")
        common_options = {
            "max_batch_size": 1,
            "max_num_tokens": 2048,
            "multimodal_config": {"encoder_cache_max_bytes": 0},
        }
        encoder_options = tmp_path / "native-encoder.json"
        encoder_options.write_text(json.dumps(common_options))
        options = tmp_path / "native-epd.json"
        options.write_text(
            json.dumps(
                {
                    **common_options,
                    "kv_cache_config": {
                        "max_tokens": 2048,
                        "free_gpu_memory_fraction": 0.10,
                        "enable_block_reuse": False,
                    },
                }
            )
        )
        config = replace(
            config,
            env={
                **config.env,
                "EPD_ENCODER_ARGS": str(encoder_options),
                "EPD_ENGINE_ARGS": str(options),
            },
        )
    monkeypatch.setenv("MODEL", config.model)
    monkeypatch.setenv("DYN_DISCOVERY_BACKEND", discovery_backend)
    monkeypatch.setenv("DYN_NAMESPACE", f"sidecar-{generate_random_suffix()}")
    monkeypatch.delenv("DYN_NAMESPACE_WORKER_SUFFIX", raising=False)
    monkeypatch.delenv("DYN_ROUTER_PREDICTED_TTL_SECS", raising=False)
    monkeypatch.delenv("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", raising=False)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    for name, indices in config.gpu_env.items():
        devices = map_cuda_visible_devices(indices, visible).split(",")
        assert (
            len(set(devices)) == len(indices) and "-1" not in devices
        ), f"{name} requires {len(indices)} distinct visible GPU(s)"
        monkeypatch.setenv(name, ",".join(devices))
    for name, (block_size, port_range) in config.port_env.items():
        ports = allocate_contiguous_ports(1, block_size, port_range.value)
        request.addfinalizer(lambda ports=ports: deallocate_ports(ports))
        monkeypatch.setenv(name, str(ports[0]))
    if config.needs_minio_lora:
        request.getfixturevalue("minio_lora_service")
    return config


@pytest.mark.parametrize(
    ("sidecar_config_test", "discovery_backend", "request_plane", "event_plane"),
    sidecar_test_params,
    indirect=True,
)
@pytest.mark.sidecar
@pytest.mark.e2e
@pytest.mark.engine_ports
@pytest.mark.parametrize("num_system_ports", [4], indirect=True)
def test_serve_deployment(
    sidecar_config_test,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    num_system_ports,
    predownload_models,
    tmp_path,
    monkeypatch,
):
    """Launch a sidecar deployment and run its configured request payloads."""
    assert (
        num_system_ports >= 2
    ), "serve tests require at least SYSTEM_PORT1 + SYSTEM_PORT2"
    config = sidecar_config_test
    if isinstance(config.request_payloads[0], EncoderImagePayload):
        payloads = [
            replace(payload, baseline_path=tmp_path / f"{payload.color}-baseline.json")
            for payload in config.request_payloads
        ]
        model_path = config.model
        baseline = replace(
            config,
            name=config.name + "_baseline",
            script_name="agg.sh",
            model=model_path,
            health_check_worker_count=1,
            env={**config.env, "AGG_ENGINE_ARGS": config.env["EPD_ENGINE_ARGS"]},
            request_payloads=[
                replace(payload, is_baseline=True) for payload in payloads
            ],
        )
        with monkeypatch.context() as baseline_env:
            baseline_env.setenv("MODEL", model_path)
            baseline_env.setenv("DYN_NAMESPACE", f"baseline-{generate_random_suffix()}")
            baseline_env.setenv(
                "DYN_TEST_OUTPUT_PATH",
                str(pathlib.Path(resolve_test_output_path(".")) / "baseline"),
            )
            for name in (
                "TRTLLM_OPENENGINE_ENCODER_TRANSFER",
                "TRTLLM_OPENENGINE_ENCODER_MODEL_REVISION",
                "TRTLLM_OPENENGINE_ENCODER_ENDPOINT",
            ):
                baseline_env.delenv(name, raising=False)
            run_serve_deployment(baseline, request, ports=dynamo_dynamic_ports)
        config = replace(config, request_payloads=payloads)
    run_serve_deployment(config, request, ports=dynamo_dynamic_ports)
