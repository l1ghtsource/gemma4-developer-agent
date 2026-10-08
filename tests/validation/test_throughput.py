import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.evaluation.throughput import measure


def test_decode_benchmark_uses_requested_concurrency_and_measured_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = SimpleNamespace(active=0, peak=0, seeds=[])

    class Client:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "Client":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def post(self, url: str, *, json: dict) -> Any:
            state.active += 1
            state.peak = max(state.peak, state.active)
            state.seeds.append(json["seed"])
            await asyncio.sleep(0)
            state.active -= 1
            return SimpleNamespace(
                raise_for_status=lambda: None, json=lambda: {"usage": {"completion_tokens": 128}}
            )

    monkeypatch.setattr("gemma4_agent.evaluation.throughput.httpx.AsyncClient", Client)
    result = asyncio.run(measure(8440, {"messages": []}, 3, requests=9))
    assert state.peak == 3
    assert sorted(state.seeds) == list(range(9))
    assert result["output_tokens"] == 9 * 128
    assert result["tokens_per_s"] == pytest.approx(9 * 128 / result["wall_s"])
