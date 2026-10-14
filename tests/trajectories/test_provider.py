import asyncio
import gzip
import json
from pathlib import Path

import httpx
import pytest

from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture


def test_transport_failure_preserves_unknown_usage_and_original_cause(tmp_path: Path) -> None:
    capture = ProviderCapture(tmp_path)

    async def fail(request: httpx.Request) -> httpx.Response:
        try:
            raise OSError("Connection reset by peer")
        except OSError as exc:
            raise httpx.ReadError("Interrupted response", request=request) from exc

    async def run() -> None:
        async with CapturedClient(capture, transport=httpx.MockTransport(fail)) as client:
            with pytest.raises(httpx.ReadError):
                await client.post(
                    "http://127.0.0.1:9590/v1/chat/completions", json={"messages": []}
                )

    asyncio.run(run())
    error = json.loads((tmp_path / "transport-errors.jsonl").read_text())
    assert error["request_index"] == 0
    assert error["usage"] is None
    assert [row["type"] for row in error["causes"]] == ["ReadError", "OSError"]
    assert error["causes"][1]["message"] == "Connection reset by peer"
    assert capture.summary()["n_requests"] == 1
    assert capture.summary()["n_calls"] == 0
    assert capture.summary()["unfinished_requests"] == 1
    assert not capture.summary()["usage_complete"]
    with gzip.open(tmp_path / "requests.jsonl.gz", "rt") as stream:
        assert len(stream.readlines()) == 1


def test_successful_provider_journal_remains_complete(tmp_path: Path) -> None:
    capture = ProviderCapture(tmp_path)

    async def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"usage": {"prompt_tokens": 10, "completion_tokens": 3}}, request=request
        )

    async def run() -> None:
        async with CapturedClient(capture, transport=httpx.MockTransport(answer)) as client:
            await client.post("http://127.0.0.1:9590/v1/chat/completions", json={"messages": []})

    asyncio.run(run())
    assert capture.summary()["usage_complete"]
    assert not (tmp_path / "transport-errors.jsonl").exists()
