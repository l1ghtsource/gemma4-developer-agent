import hashlib
from copy import deepcopy
from typing import Any

import pytest

from gemma4_agent.trajectories import codex_encoding
from gemma4_agent.trajectories.codex_demonstrations import (
    demonstration_view,
    new_demonstration,
    record_demonstration_action,
    record_demonstration_final,
    record_demonstration_result,
)
from gemma4_agent.trajectories.codex_encoding import (
    GEMMA_ASSET_SHA256,
    GEMMA_REVISION,
    PROJECTION_PROFILE,
    prepare_observable_encoding_review,
    project_observable_demonstration,
)
from gemma4_agent.trajectories.contracts import StudentLimits


@pytest.fixture
def journal() -> dict[str, Any]:
    current = new_demonstration(
        task_id="mock-observable-projection",
        task_packet_sha256="a" * 64,
        agent_run_id="mock-agent",
        public_prefix=[
            {"role": "system", "content": "Original public SDK policy."},
            {"role": "user", "content": "Fix the missing-entry lookup."},
        ],
        tools=[
            {
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}},
            }
            for name in ["read_file", "submit_patch"]
        ],
    )
    for name, identifier, rationale in [
        ("read_file", "read-1", "Read the lookup before choosing its behavior.\r\nOriginal λ."),
        ("submit_patch", "submit-1", "Submit the inspected production change."),
    ]:
        current = record_demonstration_action(
            current,
            {
                "role": "assistant",
                "content": rationale,
                "tool_calls": [
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": ' {"filepath": "lookup.py"}\r\n',
                        },
                    }
                ],
            },
            capture_ref=f"mock-action:{identifier}",
        )
        current = record_demonstration_result(
            current,
            {
                "role": "tool",
                "name": name,
                "tool_call_id": identifier,
                "content": f"SYNTHETIC SDK observation:{identifier}\r\nOriginal λ.",
            },
            capture_ref=f"mock-result:{identifier}",
        )
    return record_demonstration_final(
        current,
        {"role": "assistant", "content": "The requested lookup change is complete.\r\nOriginal λ."},
        capture_ref="mock-final",
    )


@pytest.fixture
def mocked_encoding(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {}
    encoding = {
        "input_ids": [0, 9, 106, 107],
        "loss_mask": [0, 1, 1, 1],
        "labels": [-100, 9, 106, 107],
        "assistant_target_tokens": 3,
    }
    budget = {"passed": True, "errors": [], "generated_tokens": 3, "real_l4_qualified": False}

    def require_binding(
        tokenizer: Any, *, revision: str, asset_sha256: dict[str, str]
    ) -> dict[str, Any]:
        calls["binding"] = (tokenizer, revision, deepcopy(asset_sha256))
        return {"scope": "MOCK technical binding; no real tokenizer was executed"}

    def encode(
        tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        calls["encoding"] = (tokenizer, deepcopy(messages), deepcopy(tools))
        return deepcopy(encoding)

    def measure(
        tokenizer: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        limits: StudentLimits,
        tool_seconds: float,
    ) -> dict[str, Any]:
        calls["budget"] = (tokenizer, deepcopy(messages), deepcopy(tools), limits, tool_seconds)
        return deepcopy(budget)

    monkeypatch.setattr(codex_encoding, "_require_tokenizer_binding", require_binding)
    monkeypatch.setattr(codex_encoding, "training_encoding", encode)
    monkeypatch.setattr(codex_encoding, "check_limits", measure)
    return {"calls": calls, "encoding": encoding, "budget": budget}


def review(journal: dict[str, Any], tokenizer: Any = None) -> dict[str, Any]:
    return prepare_observable_encoding_review(
        journal,
        tokenizer,
        StudentLimits(tool_calls=60),
        2.5,
        tokenizer_revision=GEMMA_REVISION,
        tokenizer_asset_sha256=dict(GEMMA_ASSET_SHA256),
    )


def test_projection_moves_only_original_pre_action_content_and_never_changes_journal(
    journal: dict[str, Any],
) -> None:
    original = deepcopy(journal)
    before = demonstration_view(journal).messages
    projected = project_observable_demonstration(journal)
    assert journal == original
    assert projected["projection_profile"] == PROJECTION_PROFILE
    assert projected["tools"] == journal["tools"]
    for source, target in zip(before, projected["messages"], strict=True):
        if source.get("tool_calls"):
            assert target["reasoning_content"] == source["content"]
            assert target["content"] == ""
            assert target["tool_calls"] == source["tool_calls"]
            restored = deepcopy(target)
            restored["content"] = restored.pop("reasoning_content")
            assert restored == source
        else:
            assert target == source
    assert projected["messages"][-1] == before[-1]
    assert projected["source_payload_sha256"] != projected["projected_payload_sha256"]
    for row in projected["transformations"]:
        rationale = before[row["message_index"]]["content"]
        assert row["original_text_utf8_sha256"] == hashlib.sha256(rationale.encode()).hexdigest()
        assert row["native_reasoning"] is False


def test_projection_digests_are_stable_and_original_action_arguments_stay_byte_exact(
    journal: dict[str, Any],
) -> None:
    first = project_observable_demonstration(journal)
    second = project_observable_demonstration(deepcopy(journal))
    assert first == second
    call = first["messages"][2]["tool_calls"][0]
    assert call["function"]["arguments"] == ' {"filepath": "lookup.py"}\r\n'
    assert first["tokenizer_binding"]["revision"] == GEMMA_REVISION
    assert first["tokenizer_binding"]["file_sha256"] == GEMMA_ASSET_SHA256


def test_budget_and_encoding_use_the_same_projected_view_and_existing_functions(
    journal: dict[str, Any], mocked_encoding: dict[str, Any]
) -> None:
    tokenizer = object()
    original = deepcopy(journal)
    candidate = review(journal, tokenizer)
    calls = mocked_encoding["calls"]
    assert calls["encoding"] == (tokenizer, candidate["messages"], candidate["tools"])
    assert calls["budget"][:3] == calls["encoding"]
    assert calls["budget"][3].tool_calls == 60
    assert calls["budget"][4] == 2.5
    assert calls["binding"] == (tokenizer, GEMMA_REVISION, GEMMA_ASSET_SHA256)
    assert candidate["technical_passed"] is True
    assert candidate["original_message_loss_mask"] == [0, 0, 1, 0, 1, 0, 1]
    assert journal == original
    for flag in [
        "accepted",
        "training_qualified",
        "sft_export_allowed",
        "later_promotion_allowed",
        "native_reasoning_captured",
        "native_reasoning_quota_satisfied",
        "observation_masks_independently_verified",
        "provider_usage_known",
        "real_l4_qualified",
    ]:
        assert candidate[flag] is False


@pytest.mark.parametrize("corruption", ["terminal", "stop_mask", "labels", "length"])
def test_encoding_sentinel_and_mask_failures_are_retained_without_repair_or_promotion(
    journal: dict[str, Any], mocked_encoding: dict[str, Any], corruption: str
) -> None:
    encoding = mocked_encoding["encoding"]
    if corruption == "terminal":
        encoding["input_ids"][-1] = encoding["labels"][-1] = 108
    elif corruption == "stop_mask":
        encoding["loss_mask"][-1] = 0
        encoding["labels"][-1] = -100
        encoding["assistant_target_tokens"] -= 1
    elif corruption == "labels":
        encoding["labels"][1] = -100
    else:
        encoding["labels"].pop()
    candidate = review(journal)
    assert candidate["technical_passed"] is False
    assert candidate["technical_errors"]
    assert candidate["encoding"] == encoding
    assert candidate["accepted"] is False
    assert candidate["native_reasoning_quota_satisfied"] is False


def test_over_budget_result_is_preserved_without_truncating_the_projection(
    journal: dict[str, Any], mocked_encoding: dict[str, Any]
) -> None:
    mocked_encoding["budget"].update(passed=False, errors=["generated_tokens: 8200 > 8192"])
    candidate = review(journal)
    assert candidate["technical_passed"] is False
    assert candidate["technical_errors"] == ["student_budget:generated_tokens: 8200 > 8192"]
    assert candidate["messages"] == project_observable_demonstration(journal)["messages"]


def test_incomplete_projection_can_be_inspected_but_cannot_prepare_training_encoding(
    journal: dict[str, Any], mocked_encoding: dict[str, Any]
) -> None:
    partial = deepcopy(journal)
    partial["events"] = partial["events"][:1]
    assert project_observable_demonstration(partial)["complete"] is False
    with pytest.raises(ValueError, match="Incomplete or unanswered"):
        review(partial)
    assert mocked_encoding["calls"] == {}


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), True])
def test_unknown_or_invalid_tool_time_cannot_qualify_budget_measurement(
    journal: dict[str, Any], seconds: Any
) -> None:
    with pytest.raises(ValueError, match="finite nonnegative"):
        prepare_observable_encoding_review(
            journal,
            object(),
            StudentLimits(),
            seconds,
            tokenizer_revision=GEMMA_REVISION,
            tokenizer_asset_sha256=dict(GEMMA_ASSET_SHA256),
        )


def test_wrong_asset_binding_refuses_before_using_the_injected_tokenizer(
    journal: dict[str, Any],
) -> None:
    wrong = dict(GEMMA_ASSET_SHA256)
    wrong["tokenizer_config.json"] = "0" * 64
    with pytest.raises(ValueError, match="exact declared Gemma revision and assets"):
        prepare_observable_encoding_review(
            journal,
            object(),
            StudentLimits(),
            0,
            tokenizer_revision=GEMMA_REVISION,
            tokenizer_asset_sha256=wrong,
        )


def test_loaded_template_must_match_the_exact_pinned_profile(journal: dict[str, Any]) -> None:
    class WrongTemplate:
        chat_template = "A synthetic template with different causal rendering."

    with pytest.raises(ValueError, match="template differs"):
        review(journal, WrongTemplate())
