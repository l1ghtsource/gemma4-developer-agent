import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.harnesses import native_campaign
from gemma4_agent.harnesses.native_context import CONTEXT_POLICY
from gemma4_agent.harnesses.native_gemma import GemmaReasoningBridge
from gemma4_agent.harnesses.native_swe_context import install_completion_audit


def test_reasoning_bridge_preserves_tool_calls_and_separates_api_thoughts_from_final() -> None:
    bridge = GemmaReasoningBridge()
    tool = SimpleNamespace(id="tool_1")
    message = SimpleNamespace(
        reasoning_content="Inspect the parser before editing.",
        content="I will inspect the parser.",
        tool_calls=[tool],
    )
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    bridge.observe(response)
    assert message.content == "Inspect the parser before editing.\n\nI will inspect the parser."
    assert message.tool_calls == [tool]
    native = [
        {"role": "user", "content": "Original issue"},
        {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [{"id": "tool_1", "function": {"arguments": '{"path":"/repo"}'}}],
        },
    ]
    before = copy.deepcopy(native)
    actual = bridge.forward_messages(native)
    assert native == before
    assert actual[1]["reasoning"] == "Inspect the parser before editing."
    assert actual[1]["content"] == "I will inspect the parser."
    assert actual[1]["tool_calls"] == native[1]["tool_calls"]
    assert actual[0] == native[0]
    assert bridge.stats["reasoning_history_messages"] == 1


def test_provider_alias_does_not_duplicate_or_overwrite_existing_reasoning() -> None:
    bridge = GemmaReasoningBridge()
    native = [
        {"role": "assistant", "reasoning_content": "Separate thoughts", "content": None},
        {"role": "assistant", "reasoning_content": "Other", "reasoning": "Already mapped"},
        {"role": "assistant", "content": "No reasoning"},
    ]
    actual = bridge.prepare_messages(native)
    assert actual[0]["reasoning"] == "Separate thoughts"
    assert actual[1]["reasoning"] == "Already mapped"
    assert actual[2] == native[2]
    assert "reasoning" not in native[0]


def test_completion_archive_retains_raw_provider_content_before_native_adaptation(
    tmp_path: Path,
) -> None:
    seen: list[dict[str, Any]] = []
    message = SimpleNamespace(
        content=None, reasoning_content="Check the fixture.", tool_calls=[SimpleNamespace(id="1")]
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(
            model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        ),
        model_dump=lambda **kwargs: {"choices": [{"message": {"content": message.content}}]},
    )

    def original(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return response

    module = SimpleNamespace(completion=original)
    bridge = GemmaReasoningBridge()
    install_completion_audit(module, tmp_path, bridge=bridge)
    history = [{"role": "user", "content": "Fixture task"}]
    assert module.completion(messages=history, temperature=0.0) is response
    assert seen[0]["messages"] == history
    assert seen[0]["temperature"] == 0.0
    saved = json.loads((tmp_path / "model_responses.jsonl").read_text())
    assert saved["response"]["choices"][0]["message"]["content"] is None
    assert response.choices[0].message.content == "Check the fixture."


@pytest.mark.parametrize("round_trip", [True, False])
def test_swe_probe_requires_reasoning_in_actual_provider_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, round_trip: bool
) -> None:
    attempt = tmp_path / "attempt"
    native = attempt / "native"
    native.mkdir(parents=True)
    (native / "trajectory.json").write_text("[]")
    (native / "result.json").write_text(
        json.dumps(
            {
                "context_policy_stats": {"queries": 2, "max_prompt_tokens": 1000},
                "gemma_reasoning_bridge_stats": {"reasoning_responses": 2},
                "native_classes": {},
                "prompt_sha256": {},
            }
        )
    )
    (attempt / "http_requests.jsonl").write_text(
        json.dumps(
            {
                "request": {
                    "max_tokens": 8192,
                    "thinking_token_budget": 4096,
                    "chat_template_kwargs": {"enable_thinking": True},
                    "messages": [
                        {
                            "role": "assistant",
                            "reasoning" if round_trip else "reasoning_content": "Inspect source",
                        }
                    ],
                }
            }
        )
        + "\n"
    )
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "upstream": {"tree_sha256": "source"},
                "native_connector": {"context_policy": CONTEXT_POLICY},
                "source_hashes": {},
            }
        )
    )

    def populate(*args: Any, **kwargs: Any) -> None:
        (tmp_path / "splits").mkdir()
        (tmp_path / "splits/eval_ids.txt").write_text("fixture\n")

    monkeypatch.setattr(native_campaign, "create_diagnostic", lambda *args: tmp_path)
    monkeypatch.setattr(native_campaign, "populate_native", populate)
    monkeypatch.setattr(native_campaign, "execute_native", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        native_campaign,
        "observations",
        lambda *args, **kwargs: [
            {
                "log_path": "attempt/native/trajectory.json",
                "evaluator_result_path": "attempt/result.json",
                "http_request_count": 2,
                "n_tool_calls": 2,
            }
        ],
    )
    if round_trip:
        native_campaign.native_probe("swe-agent", port=1, audit_port=2, policy="swe-context-v1")
        assert json.loads((tmp_path / "proof.json").read_text())["status"] == "passed"
    else:
        with pytest.raises(ValueError, match="round-trip"):
            native_campaign.native_probe("swe-agent", port=1, audit_port=2, policy="swe-context-v1")
        assert not (tmp_path / "proof.json").exists()
