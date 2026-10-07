import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.harnesses.native_context import (
    CONTEXT_POLICY,
    fit_history,
    install_context_policy,
)


@pytest.mark.parametrize("tool_api", [True, False])
def test_context_eviction_preserves_issue_latest_action_and_tool_pairs(tool_api: bool) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Original upstream instructions"},
        {"role": "user", "content": "Issue with an essential acceptance criterion"},
    ]
    for number in range(5):
        action: dict[str, Any] = {"role": "assistant", "content": f"Inspect file {number}"}
        reply = {"role": "user", "content": "<returncode>0</returncode>" + "line\n" * 500}
        if tool_api:
            action["tool_calls"] = [{"id": str(number), "function": {"arguments": "ls"}}]
            reply["role"] = "tool"
            reply["tool_call_id"] = str(number)
        messages.extend([action, reply])
    original = copy.deepcopy(messages)
    policy = CONTEXT_POLICY | {
        "context_tokens": 1300,
        "output_tokens": 100,
        "prompt_margin_tokens": 20,
        "observation_chars": 500,
        "older_observation_chars": 300,
    }
    bounded, event = fit_history(messages, lambda values: len(json.dumps(values)), policy)
    assert messages == original
    assert bounded[:2] == original[:2]
    assert any(message.get("content") == "Inspect file 4" for message in bounded)
    assert event["removed_action_groups"] > 0
    assert len(json.dumps(bounded)) + 100 + 20 <= 1300
    action_ids = {call["id"] for message in bounded for call in message.get("tool_calls", [])}
    result_ids = {message["tool_call_id"] for message in bounded if message["role"] == "tool"}
    assert action_ids == result_ids


def test_context_refuses_to_truncate_original_issue() -> None:
    messages = [{"role": "system", "content": "Rules"}, {"role": "user", "content": "x" * 40000}]
    with pytest.raises(ValueError, match="Refusing to truncate the issue"):
        fit_history(messages, lambda values: len(json.dumps(values)), CONTEXT_POLICY)
    assert messages[1]["content"] == "x" * 40000


def test_context_policy_counts_effective_tool_template_and_reserves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counted = []
    queries = []

    class Client:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def post(self, url: str, *, json: dict[str, Any]) -> Any:
            assert url == "http://localhost:8000/tokenize"
            counted.append(json)
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"count": 2000})

    monkeypatch.setattr("gemma4_agent.harnesses.native_context.httpx.Client", Client)
    model = SimpleNamespace(
        config=SimpleNamespace(model_kwargs={"temperature": 0.2}),
        query=lambda messages, **kwargs: queries.append(messages) or {"native": "response"},
    )
    request = {
        "context_policy": CONTEXT_POLICY,
        "api_base": "http://localhost:8000/v1",
        "model_name": "openai/gemma",
    }
    tools = [{"type": "function", "function": {"name": "bash"}}]
    stats = install_context_policy(
        model,
        request,
        tmp_path,
        prepare_messages=lambda messages: [
            {k: v for k, v in message.items() if k != "extra"} for message in messages
        ],
        tools=tools,
    )
    messages = [
        {"role": "system", "content": "Rules", "extra": {"private_native_trace": True}},
        {"role": "user", "content": "Issue"},
    ]
    assert model.query(messages) == {"native": "response"}
    assert counted[0]["tools"] == tools
    assert counted[0]["model"] == "gemma"
    assert counted[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "extra" not in counted[0]["messages"][0]
    assert queries == [messages]
    assert model.config.model_kwargs["temperature"] == 0.2
    assert model.config.model_kwargs["max_tokens"] == 8192
    assert stats["max_prompt_tokens"] + 8192 <= 32768
    assert json.loads((tmp_path / "context_events.jsonl").read_text())["prompt_tokens"] == 2000


def test_original_native_model_is_unchanged_without_policy(tmp_path: Path) -> None:
    model = SimpleNamespace(config=SimpleNamespace(model_kwargs={"temperature": 0.0}))
    assert (
        install_context_policy(model, {}, tmp_path, prepare_messages=lambda messages: messages)
        == {}
    )
    assert model.config.model_kwargs == {"temperature": 0.0}
