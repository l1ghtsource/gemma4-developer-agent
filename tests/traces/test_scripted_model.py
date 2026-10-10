import asyncio
from typing import Any

import httpx

from gemma4_agent.traces.scripted_model import ScriptedModel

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
