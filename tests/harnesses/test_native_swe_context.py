import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.harnesses.native_context import CONTEXT_POLICY
from gemma4_agent.harnesses.native_swe_context import (
    install_completion_audit,
    install_swe_context_policy,
    text_api_view,
)


def test_swe_cache_blocks_become_bounded_text_without_mutating_native_history() -> None:
    messages = [
        {
            "role": "tool",
            "content": [{"type": "text", "text": "source output", "cache_control": {}}],
            "cache_control": {"type": "ephemeral"},
            "tool_call_id": "call_1",
        }
    ]
    original = copy.deepcopy(messages)
    assert text_api_view(messages) == [
        {"role": "tool", "content": "source output", "tool_call_id": "call_1"}
    ]
    assert messages == original


def test_swe_policy_counts_tools_and_compacts_cached_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads: list[dict[str, Any]] = []
    forwarded: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    class Client:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["trust_env"] is False

        def post(self, url: str, *, json: dict[str, Any]) -> Any:
            assert url == "http://localhost:8000/tokenize"
            payloads.append(json)
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"count": len(str(json))},
            )

    monkeypatch.setattr("gemma4_agent.harnesses.native_swe_context.httpx.Client", Client)
    model = SimpleNamespace(
        config=SimpleNamespace(completion_kwargs={"extra_body": {"native_option": True}}),
        tools=SimpleNamespace(
            use_function_calling=True,
            tools=[{"type": "function", "function": {"name": "editor"}}],
        ),
        _query=lambda messages, **kwargs: forwarded.append((messages, kwargs)) or "original",
    )
    stats = install_swe_context_policy(
        model,
        {
            "context_policy": CONTEXT_POLICY,
            "api_base": "http://localhost:8000/v1",
            "model_name": "openai/gemma",
        },
        tmp_path,
    )
    messages = [
        {"role": "system", "content": "Original system"},
        {"role": "user", "content": [{"type": "text", "text": "Original issue"}]},
        {"role": "assistant", "content": "Inspect", "tool_calls": [{"id": "1"}]},
        {
            "role": "tool",
            "content": [{"type": "text", "text": "line\n" * 20000}],
            "tool_call_id": "1",
        },
    ]
    original = copy.deepcopy(messages)
    assert model._query(messages, n=2, temperature=0.0) == "original"
    assert messages == original
    bounded, kwargs = forwarded[0]
    assert bounded[1]["content"] == "Original issue"
    assert len(bounded[-1]["content"]) <= CONTEXT_POLICY["observation_chars"]
    assert bounded[-1]["tool_call_id"] == "1"
    assert kwargs == {"n": 2, "temperature": 0.0}
    assert payloads[0]["tools"] == model.tools.tools
    assert stats["compacted_queries"] == 1
    assert stats["max_prompt_tokens"] + 8192 < 32768
    assert model.config.completion_kwargs["max_tokens"] == 8192
    assert model.config.completion_kwargs["extra_body"]["native_option"] is True


def test_native_swe_query_is_unchanged_without_policy(tmp_path: Path) -> None:
    original_query = object()
    model = SimpleNamespace(_query=original_query)
    assert install_swe_context_policy(model, {}, tmp_path) == {}
    assert model._query is original_query


def test_usage_observer_counts_tool_and_reasoning_tokens_without_changing_response(
    tmp_path: Path,
) -> None:
    usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    response = SimpleNamespace(
        usage=SimpleNamespace(model_dump=lambda: usage),
        model_dump=lambda **kwargs: {"usage": usage, "choices": [{"message": {"content": None}}]},
    )
    module = SimpleNamespace(completion=lambda **kwargs: response)
    stats = install_completion_audit(module, tmp_path)
    assert module.completion(model="original") is response
    assert stats["input_tokens"] == 12
    assert stats["output_tokens"] == 8
    assert stats["max_context_tokens"] == 20
    assert (
        json.loads((tmp_path / "model_responses.jsonl").read_text())["response"]["usage"] == usage
    )
