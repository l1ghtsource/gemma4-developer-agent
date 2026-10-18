from copy import deepcopy
from typing import Any

import pytest

from gemma4_agent.trajectories.codex_demonstrations import (
    demonstration_view,
    new_demonstration,
    prepare_demonstration_review,
    record_demonstration_action,
    record_demonstration_final,
    record_demonstration_result,
)


@pytest.fixture
def journal() -> dict[str, Any]:
    return new_demonstration(
        task_id="synthetic-journal-control",
        task_packet_sha256="a" * 64,
        agent_run_id="mock-observable-source",
        public_prefix=[
            {"role": "system", "content": "Use the original public SDK."},
            {"role": "user", "content": "Return an empty list for an absent entry."},
        ],
        tools=[
            {
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}},
            }
            for name in ["read_file", "submit_patch"]
        ],
    )


def action(name: str = "read_file", identifier: str = "read-1") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "I will inspect the lookup before changing its missing-entry behavior.",
        "tool_calls": [
            {
                "id": identifier,
                "type": "function",
                "function": {"name": name, "arguments": ' {"filepath": "lookup.py"}\r\n'},
            }
        ],
    }


def result(name: str = "read_file", identifier: str = "read-1") -> dict[str, Any]:
    return {
        "role": "tool",
        "name": name,
        "tool_call_id": identifier,
        "content": "SYNTHETIC observation\r\nNot a native execution result.",
    }


def finish(journal: dict[str, Any]) -> dict[str, Any]:
    updated = record_demonstration_action(
        journal, action("submit_patch", "submit-1"), capture_ref="mock-capture:submit"
    )
    updated = record_demonstration_result(
        updated, result("submit_patch", "submit-1"), capture_ref="mock-capture:submit-result"
    )
    return record_demonstration_final(
        updated,
        {"role": "assistant", "content": "Updated the missing-entry behavior."},
        capture_ref="mock-capture:final",
    )


def test_original_pair_and_actual_result_are_preserved_without_mutating_inputs(
    journal: dict[str, Any],
) -> None:
    original = deepcopy(journal)
    source = action()
    source_before = deepcopy(source)
    updated = record_demonstration_action(journal, source, capture_ref="mock-capture:response")
    observed = result()
    updated = record_demonstration_result(updated, observed, capture_ref="mock-capture:result")
    assert journal == original
    assert source == source_before
    assert demonstration_view(updated).messages[-2:] == [source, observed]
    source["content"] = "A later mutable object change."
    observed["content"] = "A later mutable object change."
    assert demonstration_view(updated).messages[-2]["content"] == source_before["content"]
    assert demonstration_view(updated).messages[-1]["content"].startswith("SYNTHETIC")


@pytest.mark.parametrize("tamper", ["rationale", "result", "prefix", "declaration", "event_order"])
def test_original_payload_and_causal_prefix_changes_are_detected(
    journal: dict[str, Any], tamper: str
) -> None:
    updated = record_demonstration_action(journal, action(), capture_ref="mock-capture:response")
    updated = record_demonstration_result(updated, result(), capture_ref="mock-capture:result")
    if tamper == "rationale":
        updated["events"][0]["message"]["content"] = "Post-hoc explanation."
    elif tamper == "result":
        updated["events"][1]["message"]["content"] = "A fabricated replacement."
    elif tamper == "prefix":
        updated["public_prefix"][1]["content"] = "A different issue."
    elif tamper == "declaration":
        updated["tools"][0]["function"]["parameters"]["description"] = "Changed schema."
    else:
        updated["events"].reverse()
    with pytest.raises(ValueError, match=r"prefix|digest|order"):
        demonstration_view(updated)


def test_pending_action_retains_unknown_boundary_and_cannot_make_review_targets(
    journal: dict[str, Any],
) -> None:
    updated = record_demonstration_action(journal, action(), capture_ref="mock-capture:response")
    assert demonstration_view(updated).pending_call == action()["tool_calls"][0]
    with pytest.raises(ValueError, match="pending result"):
        record_demonstration_action(
            updated, action(identifier="read-2"), capture_ref="mock-capture:second-response"
        )
    with pytest.raises(ValueError, match="Incomplete or unanswered"):
        prepare_demonstration_review(updated)


@pytest.mark.parametrize("change", ["id", "name", "role"])
def test_external_result_must_bind_the_pending_original_call(
    journal: dict[str, Any], change: str
) -> None:
    updated = record_demonstration_action(journal, action(), capture_ref="mock-capture:response")
    observation = result()
    observation[{"id": "tool_call_id", "name": "name", "role": "role"}[change]] = "different"
    with pytest.raises(ValueError, match=r"result|Result"):
        record_demonstration_result(updated, observation, capture_ref="mock-capture:result")


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content", "pseudo_reasoning"])
def test_observable_commentary_is_never_relabelled_as_native_thinking(
    journal: dict[str, Any], field: str
) -> None:
    source = action()
    source[field] = "This profile does not capture or fabricate hidden thinking."
    with pytest.raises(ValueError, match="unexpected fields"):
        record_demonstration_action(journal, source, capture_ref="mock-capture:response")


@pytest.mark.parametrize(
    "arguments",
    ['{"filepath":"one","filepath":"two"}', '["lookup.py"]', '{"x":NaN}', '{"x":1e999}'],
)
def test_ambiguous_or_non_object_original_arguments_refuse_without_repair(
    journal: dict[str, Any], arguments: str
) -> None:
    source = action()
    source["tool_calls"][0]["function"]["arguments"] = arguments
    with pytest.raises(ValueError, match="JSON"):
        record_demonstration_action(journal, source, capture_ref="mock-capture:response")


def test_undeclared_calls_and_duplicate_ids_refuse(journal: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="declared SDK"):
        record_demonstration_action(
            journal, action("run_command"), capture_ref="mock-capture:response"
        )
    updated = record_demonstration_action(journal, action(), capture_ref="mock-capture:response")
    updated = record_demonstration_result(updated, result(), capture_ref="mock-capture:result")
    with pytest.raises(ValueError, match="IDs must be unique"):
        record_demonstration_action(updated, action(), capture_ref="mock-capture:response-again")


def test_malformed_function_name_refuses_before_any_execution(journal: dict[str, Any]) -> None:
    source = action()
    source["tool_calls"][0]["function"]["name"] = ["read_file"]
    with pytest.raises(ValueError, match="declared SDK"):
        record_demonstration_action(journal, source, capture_ref="mock-capture:response")
    assert journal["events"] == []


def test_final_requires_actual_terminal_submit_result(journal: dict[str, Any]) -> None:
    final = {"role": "assistant", "content": "A real final answer."}
    with pytest.raises(ValueError, match="terminal submit_patch"):
        record_demonstration_final(journal, final, capture_ref="mock-capture:final")
    updated = record_demonstration_action(
        journal, action("submit_patch", "submit-1"), capture_ref="mock-capture:submit"
    )
    with pytest.raises(ValueError, match="actual result"):
        record_demonstration_final(updated, final, capture_ref="mock-capture:final")
    updated = record_demonstration_result(
        updated, result("submit_patch", "submit-1"), capture_ref="mock-capture:submit-result"
    )
    with pytest.raises(ValueError, match="follow submit_patch"):
        record_demonstration_action(updated, action(), capture_ref="mock-capture:late-action")
    with pytest.raises(ValueError, match="nonblank"):
        record_demonstration_final(
            updated, {"role": "assistant", "content": ""}, capture_ref="mock-capture:empty-final"
        )
    complete = record_demonstration_final(updated, final, capture_ref="mock-capture:final")
    with pytest.raises(ValueError, match="after the real final"):
        record_demonstration_action(complete, action(), capture_ref="mock-capture:after-final")


def test_review_targets_mask_observations_but_cannot_claim_admission_or_native_reasoning(
    journal: dict[str, Any],
) -> None:
    complete = finish(journal)
    candidate = prepare_demonstration_review(complete)
    assert candidate["message_loss_mask"] == [0, 0, 1, 0, 1]
    assert candidate["messages"] == demonstration_view(complete).messages
    for field in [
        "accepted",
        "training_qualified",
        "sft_export_allowed",
        "later_promotion_allowed",
        "native_reasoning_quota_satisfied",
        "source_authenticated",
        "argument_schema_validated",
        "token_masks_measured",
        "student_budgets_measured",
        "provider_usage_measured",
    ]:
        assert candidate[field] is False
    assert "teacher_terms_and_data_rights" in candidate["required_external_checks"]
    assert "double_native_verification" in candidate["required_external_checks"]


def test_concise_rationale_limit_does_not_trim_original_text(journal: dict[str, Any]) -> None:
    journal["max_rationale_chars"] = 4
    with pytest.raises(ValueError, match="character bound"):
        record_demonstration_action(journal, action(), capture_ref="mock-capture:response")
    assert journal["events"] == []
