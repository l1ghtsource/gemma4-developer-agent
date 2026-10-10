import contextlib
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.evaluation.gemma4_parser import apply_parser_overlay, build_parser_overlay
from gemma4_agent.traces.harness import MODEL_ALIAS
from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay


def replica_environment(base: dict[str, str], gpu: int, cuda_compat: Path | None) -> dict[str, str]:
    """Pin one replica to its GPU, keep it offline and put the CUDA compat libraries first."""
    environment = base | {
        "CUDA_VISIBLE_DEVICES": str(gpu),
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
) -> list[Any]:
    """Start one TP1 Gemma replica per allocated GPU with the team's serving overlays."""
    if cuda_compat is not None and not cuda_compat.is_dir():
        raise FileNotFoundError(f"CUDA compatibility libraries not found: {cuda_compat}")
    from adk_submission import VllmConfig, VllmServer  # ty: ignore[unresolved-import]

    run = new_run_directory(diagnostic)
    overlay, _ = verified_serving_overlay(root)
    parser, _ = build_parser_overlay(root, run / "parser-overlay")
    servers: list[Any] = []
    for offset, gpu in enumerate(gpus):
        server = VllmServer(
            VllmConfig(
                model=str(root / "models" / MODEL_ALIAS),
                port=base_port + offset,
                host="127.0.0.1",
                tool_call_parser="gemma4",
                reasoning_parser="gemma4",
                max_model_len=32768,
                dtype="bfloat16",
                enable_lora=False,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.90,
                startup_timeout=1200,
                extra_args=["--max-num-seqs", "64", "--served-model-name", MODEL_ALIAS],
            )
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
) -> None:
    signal.signal(signal.SIGTERM, _terminate)
    servers = start_servers(root, diagnostic, gpus, base_port, cuda_compat)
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
