import contextlib
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.evaluation.gemma4_parser import apply_parser_overlay, build_parser_overlay
from gemma4_agent.traces.harness import MODEL_ALIAS, adapter_manifest
from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay

LORA_SETTINGS = {"enable_lora": True, "max_loras": 8, "max_lora_rank": 128}


def gpu_memory(gpus: list[int]) -> dict[int, tuple[int, int]]:
    """Free and total MiB of the given physical GPUs."""
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    table = {}
    for line in output.strip().splitlines():
        index, free, total = (int(value) for value in line.split(","))
        table[index] = (free, total)
    return {gpu: table[gpu] for gpu in gpus}


def memory_fraction(
    free_mib: int, total_mib: int, reserve_mib: int = 4096, ceiling: float = 0.90
) -> float:
    """vLLM's memory fraction, leaving room for processes already on the GPU."""
    fraction = min(ceiling, (free_mib - reserve_mib) / total_mib)
    if fraction <= 0.5:
        raise RuntimeError(f"GPU has {free_mib} MiB free of {total_mib}; not enough to serve")
    return round(fraction, 3)


def replica_environment(base: dict[str, str], gpu: int, cuda_compat: Path | None) -> dict[str, str]:
    """Pin one replica to its nvidia-smi-numbered GPU, keep it offline, compat libraries first."""
    environment = base | {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "GLOO_SOCKET_IFNAME": "lo",
        "NCCL_SOCKET_IFNAME": "lo",
        "VLLM_HOST_IP": "127.0.0.1",
        "HF_HUB_OFFLINE": "1",
    }
    if cuda_compat is not None:
        existing = base.get("LD_LIBRARY_PATH", "")
        environment["LD_LIBRARY_PATH"] = (
            f"{cuda_compat}:{existing}" if existing else str(cuda_compat)
        )
    return environment


def new_run_directory(diagnostic: Path) -> Path:
    """A directory for one start, so a restart never reuses an earlier overlay or log."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run = diagnostic / stamp
    suffix = 0
    while run.exists():
        suffix += 1
        run = diagnostic / f"{stamp}-{suffix}"
    run.mkdir(parents=True)
    return run


def start_servers(
    root: Path,
    diagnostic: Path,
    gpus: list[int],
    base_port: int,
    cuda_compat: Path | None = None,
    *,
    adapters_from: Path | None = None,
    memory: dict[int, float] | None = None,
) -> list[Any]:
    """Start one TP1 Gemma replica per allocated GPU with the team's serving overlays.

    With `adapters_from`, each replica also serves the package's LoRA adapters; `memory` maps a GPU
    to the fraction of its memory vLLM may use (0.90 when absent).
    """
    if cuda_compat is not None and not cuda_compat.is_dir():
        raise FileNotFoundError(f"CUDA compatibility libraries not found: {cuda_compat}")
    from adk_submission import VllmConfig, VllmServer  # ty: ignore[unresolved-import]

    manifest = adapter_manifest(adapters_from) if adapters_from is not None else None
    if manifest is not None and not manifest.adapters:
        raise ValueError(f"Package {adapters_from} has no adapters")
    lora = LORA_SETTINGS if manifest is not None else {"enable_lora": False}
    run = new_run_directory(diagnostic)
    overlay, _ = verified_serving_overlay(root)
    parser, _ = build_parser_overlay(root, run / "parser-overlay")
    servers: list[Any] = []
    for offset, gpu in enumerate(gpus):
        config = VllmConfig(
            model=str(root / "models" / MODEL_ALIAS),
            port=base_port + offset,
            host="127.0.0.1",
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            max_model_len=32768,
            dtype="bfloat16",
            **lora,
            tensor_parallel_size=1,
            gpu_memory_utilization=(memory or {}).get(gpu, 0.90),
            startup_timeout=1200,
            extra_args=["--max-num-seqs", "64", "--served-model-name", MODEL_ALIAS],
        )
        server = (
            VllmServer(config, adapter_manifest=manifest)
            if manifest is not None
            else VllmServer(config)
        )
        server.log_path = str(run / f"vllm-gpu{gpu}.log")
        apply_serving_overlay(server, overlay)
        apply_parser_overlay(server, parser)
        build = server.build_env

        def environment(build: Any = build, gpu: int = gpu) -> dict[str, str]:
            return replica_environment(build(), gpu, cuda_compat)

        server.build_env = environment
        servers.append(server)
    try:
        with ThreadPoolExecutor(max_workers=len(servers)) as pool:
            for gpu, server, started in zip(
                gpus, servers, pool.map(lambda item: item.start(), servers), strict=True
            ):
                if started is False:
                    raise RuntimeError(
                        f"vLLM replica on GPU {gpu} failed to start; see {server.log_path}"
                    )
        for offset in range(len(gpus)):
            httpx.get(
                f"http://127.0.0.1:{base_port + offset}/health", trust_env=False, timeout=30
            ).raise_for_status()
        if manifest is not None:
            for offset in range(len(gpus)):
                served = httpx.get(
                    f"http://127.0.0.1:{base_port + offset}/v1/models", trust_env=False, timeout=30
                ).json()
                names = {item["id"] for item in served["data"]}
                missing = sorted(set(manifest.adapters) - names)
                if missing:
                    raise RuntimeError(f"Adapters {missing} are absent from the live model list")
    except BaseException:
        stop_servers(servers)
        raise
    return servers


def stop_servers(servers: list[Any]) -> None:
    for server in servers:
        with contextlib.suppress(Exception):
            server.stop()


def _terminate(signum: int, frame: Any) -> None:
    raise SystemExit(0)


def serve_forever(
    root: Path,
    diagnostic: Path,
    gpus: list[int],
    base_port: int,
    cuda_compat: Path | None = None,
    adapters_from: Path | None = None,
    memory: dict[int, float] | None = None,
) -> None:
    signal.signal(signal.SIGTERM, _terminate)
    servers = start_servers(
        root, diagnostic, gpus, base_port, cuda_compat, adapters_from=adapters_from, memory=memory
    )
    print(
        f"Serving {MODEL_ALIAS} on ports {base_port}-{base_port + len(gpus) - 1}; "
        f"logs in {Path(servers[0].log_path).parent}",
        flush=True,
    )
    try:
        while True:
            time.sleep(60)
    finally:
        stop_servers(servers)
