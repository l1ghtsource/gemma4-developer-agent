import asyncio
import importlib.util
import sys
from pathlib import Path


def run_native_pool(runtime: Path, transport_map: dict[int, int], arguments: list[str]) -> int:
    """Run the unchanged NativeSandbox pool through declared local capture transports.

    Health, model roots and metrics come through the proxy unchanged. Only the
    /proc discovery port maps to the actual upstream vLLM listener. The original
    LoRA file hashes, ranks, flags and compatibility checks remain authoritative.
    """
    if (
        not transport_map
        or len(set(transport_map.values())) != len(transport_map)
        or set(transport_map) & set(transport_map.values())
        or any(
            type(p) is not int or not 0 < p < 65536 for pair in transport_map.items() for p in pair
        )
    ):
        raise ValueError("Declare distinct local proxy and upstream ports")
    path = runtime / "scripts/ext/run_pool.py"
    spec = importlib.util.spec_from_file_location("_exact_native_pool", path)
    if spec is None or spec.loader is None:
        raise ValueError("Missing frozen native pool")
    pool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pool
    spec.loader.exec_module(pool)
    original = pool.vllm_cmdlines

    def actual_vllm_cmdlines(port: int) -> list[tuple[str, ...]]:
        if port not in transport_map:
            raise ValueError("Pool port has no declared upstream vLLM identity")
        return original(transport_map[port])

    pool.__dict__["vllm_cmdlines"] = actual_vllm_cmdlines
    previous = sys.argv
    sys.argv = [str(path), *arguments]
    try:
        return asyncio.run(pool.main())
    finally:
        sys.argv = previous
