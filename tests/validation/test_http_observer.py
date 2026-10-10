import asyncio
import json
from pathlib import Path

import httpx
import pytest

from gemma4_agent.evaluation.http_observer import HttpObserver


@pytest.fixture
def observer(tmp_path: Path) -> HttpObserver:
    return HttpObserver(
        tmp_path,
        {
            "temperature": 0.2,
            "top_p": 0.95,
            "max_output_tokens": 8192,
            "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
        },
        "Pinned summary: ",
    )


@pytest.fixture
def payload() -> dict:
    return {
        "model": "gemma",
        "messages": [{"role": "user", "content": "Solve"}],
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": 8192,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": 4096,
    }


def test_observer_keeps_request_bytes_and_response_content_unchanged(
    observer: HttpObserver, payload: dict
) -> None:
    body = json.dumps(payload).encode()
    result = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "function": {
                                "name": "edit_file",
                                "arguments": '{"new_string":"x\\nold_string: y"}',
                            }
                        }
                    ],
                },
            }
        ],
        "usage": {"completion_tokens": 123},
    }

    async def check() -> None:
        request = httpx.Request("POST", "http://localhost/v1/chat/completions", content=body)
        await observer.request(request)
        assert request.content == body
        response = httpx.Response(200, json=result, request=request)
        await observer.response(response)
        assert response.json() == result

    asyncio.run(check())
    rows = [
        json.loads(s) for s in (observer.output / "http_responses.jsonl").read_text().splitlines()
    ]
    assert rows[0]["usage"]["completion_tokens"] == 123
    assert rows[0]["request_number"] == 1
    assert rows[0]["choices"] == result["choices"]


def test_changed_sampling_is_rejected_before_the_provider(
    observer: HttpObserver, payload: dict
) -> None:
    payload["temperature"] = 0

    async def check() -> None:
        request = httpx.Request("POST", "http://localhost/v1/chat/completions", json=payload)
        await observer.request(request)

    with pytest.raises(ValueError, match="HTTP"):
        asyncio.run(check())
    assert observer.errors


def test_declared_stage_sampling_is_observed_without_mutating_the_request(
    observer: HttpObserver, payload: dict
) -> None:
    observer.stage_sampling = {
        "query_plan": observer.sampling
        | {
            "max_output_tokens": 512,
            "thinking_config": {"include_thoughts": True, "thinking_budget": 128},
        }
    }
    payload.update(max_tokens=512, thinking_token_budget=128)
    body = json.dumps(payload).encode()
    request = httpx.Request("POST", "http://localhost/v1/chat/completions", content=body)
    asyncio.run(observer.request(request))
    assert request.content == body
    row = json.loads((observer.output / "http_requests.jsonl").read_text())
    assert row["sampling_role"] == "query_plan"
    assert not observer.errors
    payload["thinking_token_budget"] = 256
    with pytest.raises(ValueError, match="HTTP"):
        asyncio.run(
            observer.request(
                httpx.Request("POST", "http://localhost/v1/chat/completions", json=payload)
            )
        )


def test_cancelled_sdk_request_closes_upstream_connection(
    observer: HttpObserver, payload: dict
) -> None:
    async def check() -> None:
        started, disconnected = asyncio.Event(), asyncio.Event()

        async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            headers = await reader.readuntil(b"\r\n\r\n")
            size = int(
                next(
                    s.split(b":", 1)[1]
                    for s in headers.splitlines()
                    if s.lower().startswith(b"content-length:")
                )
            )
            await reader.readexactly(size)
            started.set()
            await reader.read()
            disconnected.set()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        async with server, observer.client() as client:
            port = server.sockets[0].getsockname()[1]
            call = asyncio.create_task(
                client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload)
            )
            await asyncio.wait_for(started.wait(), 2)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            await asyncio.wait_for(disconnected.wait(), 2)

    asyncio.run(check())


def test_disabled_thinking_allows_the_sdk_to_omit_only_its_zero_budget(
    observer: HttpObserver, payload: dict
) -> None:
    observer.stage_sampling = {
        "finish": {
            "temperature": 0.0,
            "max_output_tokens": 128,
            "thinking_config": {"include_thoughts": False, "thinking_budget": 0},
        }
    }
    payload.update(
        temperature=0.0,
        max_completion_tokens=128,
        chat_template_kwargs={"enable_thinking": False},
    )
    for key in ("max_tokens", "top_p", "thinking_token_budget"):
        payload.pop(key)
    body = json.dumps(payload).encode()
    request = httpx.Request("POST", "http://localhost/v1/chat/completions", content=body)
    asyncio.run(observer.request(request))
    assert request.content == body
    row = json.loads((observer.output / "http_requests.jsonl").read_text())
    assert row["sampling_role"] == "finish"
    payload["thinking_token_budget"] = 512
    with pytest.raises(ValueError, match="thinking budget"):
        asyncio.run(
            observer.request(
                httpx.Request("POST", "http://localhost/v1/chat/completions", json=payload)
            )
        )


@pytest.mark.parametrize("budget", [128, 1024, 4096])
def test_compaction_inherits_the_registered_model_thinking_route(
    observer: HttpObserver, budget: int
) -> None:
    observer.sampling = observer.sampling | {
        "thinking_config": {"include_thoughts": True, "thinking_budget": budget}
    }
    payload = {
        "model": "gemma",
        "messages": [{"role": "user", "content": "Pinned summary: previous actions"}],
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": budget,
    }
    body = json.dumps(payload).encode()
    request = httpx.Request("POST", "http://localhost/v1/chat/completions", content=body)
    asyncio.run(observer.request(request))
    assert request.content == body
    assert not observer.errors
    row = json.loads((observer.output / "http_requests.jsonl").read_text())
    assert row["request_kind"] == "official_compaction"
    payload["thinking_token_budget"] = budget + 1
    with pytest.raises(ValueError, match="HTTP thinking budget"):
        asyncio.run(
            observer.request(
                httpx.Request("POST", "http://localhost/v1/chat/completions", json=payload)
            )
        )
    payload["thinking_token_budget"] = budget
    payload["max_tokens"] = 4096
    with pytest.raises(ValueError, match="compaction max_tokens"):
        asyncio.run(
            observer.request(
                httpx.Request("POST", "http://localhost/v1/chat/completions", json=payload)
            )
        )


@pytest.mark.parametrize("compaction", [False, True])
@pytest.mark.parametrize(
    ("thinking", "enabled", "budget"),
    [
        ({"include_thoughts": False, "thinking_budget": 4096}, True, 4096),
        ({"include_thoughts": True, "thinking_budget": 0}, False, None),
        ({"include_thoughts": False, "thinking_level": "LOW"}, True, None),
        (
            {"include_thoughts": True, "thinking_budget": 4096, "thinking_level": "NONE"},
            False,
            None,
        ),
    ],
)
def test_thought_history_does_not_override_compiled_reasoning_mode(
    observer: HttpObserver,
    payload: dict,
    compaction: bool,
    thinking: dict,
    enabled: bool,
    budget: int | None,
) -> None:
    observer.sampling = observer.sampling | {"thinking_config": thinking}
    payload["chat_template_kwargs"] = {"enable_thinking": enabled}
    payload.pop("thinking_token_budget")
    if budget is not None:
        payload["thinking_token_budget"] = budget
    if compaction:
        payload["messages"] = [{"role": "user", "content": "Pinned summary: previous actions"}]
        for key in ("temperature", "top_p", "max_tokens"):
            payload.pop(key)
    body = json.dumps(payload).encode()
    request = httpx.Request("POST", "http://localhost/v1/chat/completions", content=body)
    asyncio.run(observer.request(request))
    assert request.content == body
    assert not observer.errors
    row = json.loads((observer.output / "http_requests.jsonl").read_text())
    assert row["request_kind"] == ("official_compaction" if compaction else "agent")
    payload["chat_template_kwargs"]["enable_thinking"] = not enabled
    with pytest.raises(ValueError, match="HTTP thinking mode"):
        asyncio.run(
            observer.request(
                httpx.Request("POST", "http://localhost/v1/chat/completions", json=payload)
            )
        )
