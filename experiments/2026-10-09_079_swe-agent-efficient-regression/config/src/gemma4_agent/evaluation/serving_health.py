import asyncio
import time
from pathlib import Path

import httpx

from scripts.runtime.research_state import write_json

HEALTH_POLICY = {"interval_s": 10, "timeout_s": 5, "consecutive_failures": 3}


async def watch_health(
    ports: list[int],
    evidence: Path,
    *,
    interval_s: float = HEALTH_POLICY["interval_s"],
    timeout_s: float = HEALTH_POLICY["timeout_s"],
    consecutive_failures: int = HEALTH_POLICY["consecutive_failures"],
) -> None:
    """Abort infrastructure stalls; responsive servers impose no task duration limit."""
    counts = dict.fromkeys(ports, 0)
    async with httpx.AsyncClient(trust_env=False, timeout=timeout_s) as client:

        async def probe(port: int) -> str | None:
            try:
                response = await client.get(f"http://127.0.0.1:{port}/health")
                response.raise_for_status()
            except httpx.HTTPError as error:
                return f"{type(error).__name__}: {error}"
            return None

        while True:
            await asyncio.sleep(interval_s)
            results = await asyncio.gather(*(probe(port) for port in ports))
            for port, error in zip(ports, results, strict=True):
                counts[port] = counts[port] + 1 if error is not None else 0
                if counts[port] >= consecutive_failures:
                    write_json(
                        evidence,
                        {
                            "at_unix_s": time.time(),
                            "port": port,
                            "consecutive_failures": counts[port],
                            "last_error": error,
                            "policy": {
                                "interval_s": interval_s,
                                "timeout_s": timeout_s,
                                "consecutive_failures": consecutive_failures,
                            },
                            "reason": "Serving HTTP health route unavailable; preserve all observations and abort the campaign",
                        },
                    )
                    raise RuntimeError(f"Serving health route unavailable on port {port}: {error}")
