import asyncio
import gzip
import json
import time
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.trajectories.compression import fit_request
from gemma4_agent.trajectories.contracts import write_json
from gemma4_agent.trajectories.structured import stage_response_format
from gemma4_agent.trajectories.teacher_protocol import (
    teacher_api_key,
    teacher_options,
    teacher_request_tokens,
)


class CapturedClient(httpx.AsyncClient):
    def __init__(
        self,
        capture: "ProviderCapture",
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.capture = capture
        super().__init__(
            event_hooks={"request": [capture.request], "response": [capture.response]},
            timeout=1900,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
            transport=transport,
            headers=headers,
        )

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        try:
            return await super().send(request, **kwargs)
        except httpx.TransportError as exc:
            self.capture.transport_failure(request, exc)
            raise


class ProviderCapture:
    """Preserve full provider messages, reasoning and usage without credentials."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.calls: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.started: dict[int, tuple[float, dict[str, Any]]] = {}

    async def request(self, request: httpx.Request) -> None:
        body = json.loads((await request.aread()).decode())
        self.started[id(request)] = (time.monotonic(), body)
        self.requests.append(body)
        with gzip.open(self.directory / "requests.jsonl.gz", "at") as stream:
            stream.write(
                json.dumps({"index": len(self.requests) - 1, "request": body}, ensure_ascii=False)
                + "\n"
            )

    async def response(self, response: httpx.Response) -> None:
        started, body = self.started[id(response.request)]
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
        del self.started[id(response.request)]

    def client(self) -> httpx.AsyncClient:
        return CapturedClient(self)

    def transport_failure(self, request: httpx.Request, error: httpx.TransportError) -> None:
        """Retain transport causes and unknown usage; never retry an uncosted request silently."""
        started, body = self.started[id(request)]
        causes = []
        current: BaseException | None = error
        while current is not None:
            causes.append({"type": type(current).__name__, "message": str(current)})
            current = current.__cause__
        record = {
            "request_index": next(i for i, row in enumerate(self.requests) if row is body),
            "wall_s": time.monotonic() - started,
            "causes": causes,
            "usage": None,
            "scope": "Unanswered provider request; no automatic retry",
        }
        with (self.directory / "transport-errors.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        usage = []
        for call in self.calls:
            response = call["response"]
            row = response.get("usage") if isinstance(response, dict) else None
            usage.append({"index": call["index"], "wall_s": call["wall_s"], "usage": row})
        return {
            "n_calls": len(self.calls),
            "n_requests": len(self.requests),
            "unfinished_requests": len(self.started),
            "calls": usage,
            "usage_complete": bool(usage)
            and not self.started
            and all(
                isinstance(row["usage"], dict)
                and all(
                    isinstance(row["usage"].get(key), int)
                    for key in ("prompt_tokens", "completion_tokens")
                )
                for row in usage
            ),
            "pricing": "Provider tokens and wall seconds recorded; no assumed API price",
        }


def teacher_client(capture: ProviderCapture, config: Any) -> httpx.AsyncClient:
    """Attach an explicitly configured credential without capturing request headers."""
    key = teacher_api_key(config)
    return (
        CapturedClient(capture, headers={"Authorization": "Bearer " + key})
        if key
        else capture.client()
    )


async def compress(
    config: Any, directory: Path, request: list[dict[str, str]]
) -> tuple[str, dict[str, Any]]:
    if config.teacher_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.teacher_tokenizer, local_files_only=True)
        if tokenizer is None:
            raise ValueError("Teacher tokenizer could not be loaded")

        def count_tokens(messages: list[dict[str, str]]) -> int:
            return teacher_request_tokens(
                config, tokenizer, {"messages": messages, **teacher_options(config, "max")}
            )

        request = fit_request(request, count_tokens, config.teacher_context_tokens - 16384 - 8192)
        (directory / "effective_compression_request.json").write_text(
            json.dumps(request, ensure_ascii=False)
        )
    capture = ProviderCapture(directory)
    async with teacher_client(capture, config) as client:
        response = await client.post(
            config.endpoint + "/chat/completions",
            json={
                "model": config.model,
                "messages": request,
                "temperature": 0.2,
                "max_tokens": 16384,
                "stream": False,
                **teacher_options(config, "max"),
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


async def structured_call(
    config: Any, directory: Path, messages: list[dict[str, str]]
) -> tuple[str, dict[str, Any]]:
    """Cost every judge/compiler call and reject oversized inputs without discarding evidence."""
    directory.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.teacher_tokenizer, local_files_only=True)
    if tokenizer is None:
        raise ValueError("Teacher tokenizer could not be loaded")
    count = teacher_request_tokens(
        config,
        tokenizer,
        {"messages": messages, **teacher_options(config, config.planner_reasoning_effort)},
    )
    if count + config.planner_output_tokens + 1024 > config.teacher_context_tokens:
        raise ValueError("Complete stage evidence exceeds teacher context; no records were dropped")
    (directory / "effective_request.json").write_text(json.dumps(messages, ensure_ascii=False))
    capture = ProviderCapture(directory)
    async with teacher_client(capture, config) as client:
        response = await client.post(
            config.endpoint + "/chat/completions",
            json={
                "model": config.model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": config.planner_output_tokens,
                "stream": False,
                **teacher_options(config, config.planner_reasoning_effort),
                "response_format": stage_response_format(config, messages),
            },
        )
        response.raise_for_status()
        payload = response.json()
    summary = capture.summary()
    write_json(directory / "usage.json", summary)
    text = payload["choices"][0]["message"].get("content")
    if not summary["usage_complete"] or not isinstance(text, str) or not text.strip():
        raise ValueError("Stage has no completed costed answer")
    (directory / "answer.txt").write_text(text)
    return text, summary
