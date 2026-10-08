import asyncio
import json
from pathlib import Path

import httpx
import pytest

from gemma4_agent.evaluation.serving_health import watch_health


def test_stalled_health_route_aborts_and_preserves_failure_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    async def request(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("blocked parser", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(request))
    monkeypatch.setattr(
        "gemma4_agent.evaluation.serving_health.httpx.AsyncClient", lambda **kw: client
    )
    evidence = tmp_path / "health.json"
    with pytest.raises(RuntimeError, match="8440"):
        asyncio.run(watch_health([8440], evidence, interval_s=0))
    assert attempts == 3
    assert json.loads(evidence.read_text())["consecutive_failures"] == 3


def test_success_resets_health_failures_without_limiting_task_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    async def request(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 7:
            raise asyncio.CancelledError
        return httpx.Response(200 if attempts == 3 else 503)

    client = httpx.AsyncClient(transport=httpx.MockTransport(request))
    monkeypatch.setattr(
        "gemma4_agent.evaluation.serving_health.httpx.AsyncClient", lambda **kw: client
    )
    evidence = tmp_path / "health.json"
    with pytest.raises(RuntimeError, match="8440"):
        asyncio.run(watch_health([8440], evidence, interval_s=0))
    assert attempts == 6
    assert json.loads(evidence.read_text())["consecutive_failures"] == 3
