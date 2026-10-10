import asyncio
import json
from typing import Any

import httpx
import pytest

from gemma4_agent.traces import scripted_model
from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.scripted_model import ScriptedModel, completion_text, vllm_counters

CALL = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
SCRIPT = [
    {"role": "assistant", "content": None, "tool_calls": [CALL]},
    {"role": "assistant", "content": "done"},
]


async def seven(_: dict[str, Any]) -> int:
    return 7


def exchange(model: ScriptedModel, histories: list[list[dict[str, Any]]]) -> list[httpx.Response]:
    async def scenario() -> list[httpx.Response]:
        async with httpx.AsyncClient(
            transport=model.transport(), base_url="http://scripted"
        ) as client:
            return [
                await client.post("/v1/chat/completions", json={"model": "m", "messages": history})
                for history in histories
            ]

    return asyncio.run(scenario())


def test_serves_messages_in_order() -> None:
    model = ScriptedModel(SCRIPT, seven, seven, "SUMMARIZE:")
    first, second = exchange(
        model,
        [
            [{"role": "user", "content": "task"}],
            [
                {"role": "user", "content": "task"},
                SCRIPT[0],
                {"role": "tool", "tool_call_id": "c1", "content": "x"},
            ],
        ],
    )
    assert first.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert first.json()["usage"] == {"prompt_tokens": 7, "completion_tokens": 7, "total_tokens": 14}
    assert second.json()["choices"][0]["message"]["content"] == "done"
    assert model.complete


def test_unused_closing_text_still_completes() -> None:
    model = ScriptedModel(SCRIPT, seven, seven, "SUMMARIZE:")
    exchange(model, [[{"role": "user", "content": "task"}]])
    assert model.complete


def test_unexpected_history_is_rejected() -> None:
    model = ScriptedModel(SCRIPT, seven, seven, "SUMMARIZE:")
    (response,) = exchange(model, [[{"role": "user", "content": "t"}, SCRIPT[0]]])
    assert response.status_code == 400
    assert not model.complete
    assert model.errors == ["expected 0 prior assistant messages, got 1"]


def test_compaction_and_exhaustion_are_rejected() -> None:
    model = ScriptedModel([], seven, seven, "SUMMARIZE:")
    compaction, exhausted = exchange(
        model,
        [[{"role": "user", "content": "SUMMARIZE: events"}], [{"role": "user", "content": "t"}]],
    )
    assert (compaction.status_code, exhausted.status_code) == (400, 400)
    assert model.errors == ["compaction request", "script exhausted"]


def call(identifier: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"id": identifier, "type": "function", "function": function}


def test_completion_text_is_reasoning_content_and_plain_calls() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Read the module.",
        "tool_calls": [
            call("chatcmpl-tool-1", "read_file", {"filepath": "pkg/ü.py"}),
            call("chatcmpl-tool-2", "run_command", {"command": 'grep -n "x" a.py'}),
        ],
    }
    assert completion_text(message) == (
        'Read the module.\n\nread_file{"filepath": "pkg/ü.py"}\n'
        'run_command{"command": "grep -n \\"x\\" a.py"}'
    )


def test_completion_text_of_a_closing_reply() -> None:
    message = {"role": "assistant", "content": "Done.", "reasoning": "All tests pass."}
    assert completion_text(message) == "All tests pass.\nDone.\n"


def test_completion_tokens_are_counted_as_a_plain_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"count": 11})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        scripted_model.httpx,
        "AsyncClient",
        lambda **options: client(transport=httpx.MockTransport(handler), **options),
    )
    message = {"role": "assistant", "content": "Done.", "reasoning_content": "ok"}
    _, completion = vllm_counters(8600)

    async def count() -> int:
        return await completion(message)

    assert asyncio.run(count()) == 11
    assert bodies == [
        {"model": MODEL_ALIAS, "prompt": completion_text(message), "add_special_tokens": False}
    ]
