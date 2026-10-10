import asyncio
import gzip
import json
import time
from pathlib import Path
from typing import Any

import httpx


class ProviderCapture:
    """Preserve full provider messages, reasoning and usage without credentials."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.calls: list[dict[str, Any]] = []
        self.started: dict[int, tuple[float, dict[str, Any]]] = {}

    async def request(self, request: httpx.Request) -> None:
        body = json.loads((await request.aread()).decode())
        self.started[id(request)] = (time.monotonic(), body)

    async def response(self, response: httpx.Response) -> None:
        started, body = self.started.pop(id(response.request))
        raw = (await response.aread()).decode()
        record = {
            "index": len(self.calls),
            "request": body,
            "status_code": response.status_code,
            "response": json.loads(raw)
            if response.headers.get("content-type", "").startswith("application/json")
            else raw,
            "wall_s": time.monotonic() - started,
        }
        self.calls.append(record)
        with gzip.open(self.directory / "provider.jsonl.gz", "at") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            event_hooks={"request": [self.request], "response": [self.response]},
            timeout=1900,
            trust_env=False,
        )

    def summary(self) -> dict[str, Any]:
        usage = []
        for call in self.calls:
            response = call["response"]
            row = response.get("usage") if isinstance(response, dict) else None
            usage.append({"index": call["index"], "wall_s": call["wall_s"], "usage": row})
        return {
            "n_calls": len(self.calls),
            "calls": usage,
            "usage_complete": bool(usage)
            and all(
                isinstance(row["usage"], dict)
                and all(
                    isinstance(row["usage"].get(key), int)
                    for key in ("prompt_tokens", "completion_tokens")
                )
                for row in usage
            ),
            "pricing": "Local inference: tokens and wall seconds recorded; no assumed API price",
        }


async def compress(
    config: Any, directory: Path, request: list[dict[str, str]]
) -> tuple[str, dict[str, Any]]:
    capture = ProviderCapture(directory)
    async with capture.client() as client:
        response = await client.post(
            config.endpoint + "/chat/completions",
            json={
                "model": config.model,
                "messages": request,
                "temperature": 0.2,
                "max_tokens": 16384,
                "stream": False,
                "chat_template_kwargs": {"reasoning_effort": "max"},
            },
        )
        response.raise_for_status()
        payload = response.json()
    if not capture.summary()["usage_complete"]:
        raise ValueError("Compressor provider usage is missing")
    return payload["choices"][0]["message"]["content"], capture.summary()


async def bounded_call(function: Any, *args: Any, seconds: int, **kwargs: Any) -> Any:
    async with asyncio.timeout(seconds):
        return await function(*args, **kwargs)
