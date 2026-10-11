import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gemma4_agent.traces import scripted_model
from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.replay import scripted_messages
from gemma4_agent.traces.scripted_model import (
    ScriptedModel,
    completion_text,
    same_message,
    vllm_counters,
    vllm_summarizer,
)
from gemma4_agent.traces.trajectory import load_trajectory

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
    assert model.errors == ["history does not end with the 1 most recently served of 0 messages"]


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


PREFIX = "The following is a conversation history"
COMPACTED = Path(__file__).parent / "data" / "compacted_audit"
SUMMARY_BODY = {
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "S"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
}
TASK = [{"role": "user", "content": "task"}]


def served(identifier: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [call(identifier, "read_file", {})],
    }


def summary_request() -> list[dict[str, Any]]:
    return [{"role": "user", "content": PREFIX + " ..."}]


def summarizer(body: dict[str, Any]) -> scripted_model.Summarizer:
    async def summarize(_: dict[str, Any]) -> dict[str, Any]:
        return body

    return summarize


def model_with(messages: list[dict[str, Any]], **kwargs: Any) -> ScriptedModel:
    return ScriptedModel(messages, seven, seven, PREFIX, **kwargs)


def test_summarization_requests_go_to_the_live_model() -> None:
    model = model_with([served("a"), served("b")], summarize=summarizer(SUMMARY_BODY))
    (response,) = exchange(model, [summary_request()])
    assert response.status_code == 200
    assert response.json() == SUMMARY_BODY
    assert (model.served, model.summaries, model.errors) == (0, 1, [])


def test_after_a_summary_only_the_latest_served_messages_may_remain() -> None:
    model = model_with([served("a"), served("b"), served("c")], summarize=summarizer(SUMMARY_BODY))
    *_, response = exchange(
        model,
        [
            TASK,
            [*TASK, served("a")],
            summary_request(),
            [{"role": "user", "content": "S"}, served("b")],
        ],
    )
    assert response.status_code == 200
    assert model.served == 3


def test_retained_messages_that_are_not_the_latest_are_rejected() -> None:
    model = model_with([served("a"), served("b"), served("c")], summarize=summarizer(SUMMARY_BODY))
    *_, response = exchange(
        model,
        [
            TASK,
            [*TASK, served("a")],
            summary_request(),
            [{"role": "user", "content": "S"}, served("a")],
        ],
    )
    assert response.status_code == 400
    assert "most recently served" in model.errors[-1]


def test_missing_messages_without_a_summary_are_rejected() -> None:
    model = model_with([served("a"), served("b")])
    *_, response = exchange(model, [TASK, TASK])
    assert response.status_code == 400


def test_a_failed_summary_is_recorded_not_raised() -> None:
    async def broken(_: dict[str, Any]) -> dict[str, Any]:
        raise httpx.ConnectError("refused")

    model = model_with([served("a")], summarize=broken)
    (response,) = exchange(model, [summary_request()])
    assert response.status_code == 400
    assert model.errors[-1].startswith("summary failed")


def test_two_compactions_keep_the_replay_synchronized() -> None:
    model = model_with(
        [served("a"), served("b"), served("c"), served("d")], summarize=summarizer(SUMMARY_BODY)
    )
    *_, response = exchange(
        model,
        [
            TASK,
            [*TASK, served("a")],
            summary_request(),
            [{"role": "user", "content": "S"}, served("b")],
            summary_request(),
            [{"role": "user", "content": "S2"}, served("c")],
        ],
    )
    assert response.status_code == 200
    assert (model.served, model.summaries, model.errors) == (4, 2, [])


def test_text_only_messages_match_by_content() -> None:
    assert same_message(
        {"role": "assistant", "content": "x"}, {"role": "assistant", "content": "x"}
    )
    assert not same_message(
        {"role": "assistant", "content": "x"}, {"role": "assistant", "content": "y"}
    )


def test_the_real_compacted_run_replays_in_sync() -> None:
    trajectory = load_trajectory(COMPACTED, "aaugustin__websockets-543", "u1")
    model = model_with(scripted_messages(trajectory), summarize=summarizer(SUMMARY_BODY))
    requests = [
        json.loads(line) for line in (COMPACTED / "http_requests.jsonl").read_text().splitlines()
    ]
    responses = exchange(model, [record["request"]["messages"] for record in requests])
    assert [response.status_code for response in responses] == [200] * 14, model.errors
    assert (model.served, model.summaries, model.errors) == (13, 1, [])


def test_summarization_requests_reach_the_server_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=SUMMARY_BODY)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        scripted_model.httpx,
        "AsyncClient",
        lambda **options: client(transport=httpx.MockTransport(handler), **options),
    )
    payload = {"model": MODEL_ALIAS, "messages": summary_request(), "temperature": 0.3}

    async def summarize() -> dict[str, Any]:
        return await vllm_summarizer(8600)(payload)

    assert asyncio.run(summarize()) == SUMMARY_BODY
    (request,) = sent
    assert str(request.url) == "http://127.0.0.1:8600/v1/chat/completions"
    assert json.loads(request.content) == payload
