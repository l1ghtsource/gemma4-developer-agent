import asyncio
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from scripts.runtime.research_state import write_json


async def measure(
    port: int, payload: dict[str, Any], concurrency: int, requests: int = 96
) -> dict[str, Any]:
    """Measure fixed decode work; this technical workload cannot produce a solve score."""
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    tokens: list[int] = []
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:

        async def request(number: int) -> None:
            async with semaphore:
                body = payload | {"seed": number}
                started = time.perf_counter()
                response = await client.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions", json=body
                )
                response.raise_for_status()
                result = response.json()
                tokens.append(result["usage"]["completion_tokens"])
                latencies.append(time.perf_counter() - started)

        started = time.perf_counter()
        await asyncio.gather(*(request(i) for i in range(requests)))
        elapsed = time.perf_counter() - started
    return {
        "port": port,
        "concurrency": concurrency,
        "requests": requests,
        "output_tokens": sum(tokens),
        "wall_s": elapsed,
        "tokens_per_s": sum(tokens) / elapsed,
        "requests_per_s": requests / elapsed,
        "mean_request_s": statistics.mean(latencies),
        "max_request_s": max(latencies),
    }


async def benchmark(diagnostic: Path, request_file: Path, ports: list[int]) -> int:
    """Compare concurrency on idle servers using the same recorded development prompt."""
    if len(ports) != 4:
        raise ValueError("Profiling requires four idle servers")
    # Retain an ordinary tool-using prompt, without any evaluator labels or gold data.
    records = [json.loads(line) for line in request_file.read_text().splitlines()]
    records = [r["request"] for r in records if r["request_kind"] == "agent"]
    payload = records[len(records) // 2].copy()
    payload.pop("max_completion_tokens", None)
    payload.pop("stream_options", None)
    payload.pop("thinking_token_budget", None)
    payload.update(max_tokens=256, ignore_eos=True, stream=False, temperature=0.0)
    write_json(
        diagnostic / "profile-input.json",
        {
            "source": str(request_file),
            "sha256": hashlib.sha256(request_file.read_bytes()).hexdigest(),
            "payload": payload,
            "purpose": "Fixed 256-token decode benchmark, no agent or score; sampling unchanged in research runs",
        },
        exclusive=True,
    )
    levels = [8, 12, 24, 32]
    rows = []
    for rotation in range(2):
        current = levels[rotation:] + levels[:rotation]
        results = await asyncio.gather(
            *(measure(p, payload, c) for p, c in zip(ports, current, strict=True))
        )
        rows.extend(results)
        write_json(diagnostic / "profile-results.json", {"measurements": rows})
        print(json.dumps({"rotation": rotation, "measurements": results}), flush=True)
    averages = {
        c: statistics.mean(r["tokens_per_s"] for r in rows if r["concurrency"] == c) for c in levels
    }
    # Prefer the smallest batch within 5% of the measured best throughput.
    selected = min(c for c in levels if averages[c] >= max(averages.values()) * 0.95)
    write_json(
        diagnostic / "profile-results.json",
        {
            "measurements": rows,
            "mean_tokens_per_s": averages,
            "selected_workers_per_gpu": selected,
            "speedup_vs_8": averages[selected] / averages[8],
            "limitation": "Fixed decode workload and shared prompt cache; task throughput and long-context capacity must be measured in the actual pool",
        },
    )
    return selected
