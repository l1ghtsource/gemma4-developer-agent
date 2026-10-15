import json
from copy import deepcopy

import pytest

from gemma4_agent.trajectories.assertion_review import assertion_review_request
from gemma4_agent.trajectories.assertion_scope import (
    AssertionScopePlan,
    assertion_scope_request,
    validate_assertion_scope,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.structured import parse_stage_record, stage_response_format


@pytest.fixture
def scope_messages() -> list[dict]:
    return [
        {"role": "system", "content": "Never change existing tests.\r\nPASSIVE_POLICY"},
        {"role": "user", "content": "USER_EVIDENCE: 0.6 is a counterexample."},
        {
            "role": "assistant",
            "reasoning_content": "Earlier untrusted discourse about a local example.",
            "content": None,
            "tool_calls": [{"id": "read", "function": {"arguments": "EARLIER_ACTION"}}],
        },
        {"role": "tool", "content": "TOOL_EVIDENCE: def example(arg):"},
        {
            "role": "assistant",
            "content": "The listed inputs match. Check the other inputs next.",
            "tool_calls": [{"id": "pending", "function": {"arguments": "PENDING_ACTION"}}],
        },
        {"role": "tool", "content": "FUTURE_OBSERVATION"},
        {"role": "assistant", "content": "FUTURE_ASSERTION"},
    ]


def scope_plan(messages: list[dict]) -> dict:
    assertions = json.loads(assertion_scope_request(messages, 4)[-1]["content"])["scope_assertions"]
    return {
        "questions": [
            {
                "claim_source_id": row["source_id"],
                "scope": "bounded_or_local",
                "verification_question": "What does this unchanged fragment claim about the listed inputs?",
            }
            for row in assertions
        ]
    }


def test_scope_planning_withholds_evidence_actions_future_and_probe_metadata(
    scope_messages: list[dict],
) -> None:
    original = deepcopy(scope_messages)
    request = assertion_scope_request(scope_messages, 4)
    payload = json.loads(request[-1]["content"])
    assert [row["text"] for row in payload["scope_assertions"]] == [
        "The listed inputs match.",
        "Check the other inputs next.",
    ]
    assert payload["original_instruction_scope_context"][0]["content"].endswith(
        "\r\nPASSIVE_POLICY"
    )
    assert "Earlier untrusted discourse" in json.dumps(payload["prior_assistant_scope_context"])
    for unavailable in [
        "USER_EVIDENCE",
        "TOOL_EVIDENCE",
        "EARLIER_ACTION",
        "PENDING_ACTION",
        "FUTURE_OBSERVATION",
        "FUTURE_ASSERTION",
        "eligible_kinds",
    ]:
        assert unavailable not in json.dumps(request)
    assert scope_messages == original
    changed = deepcopy(scope_messages)
    changed[1]["content"] = "DIFFERENT_USER_EVIDENCE"
    changed[3]["content"] = "DIFFERENT_TOOL_EVIDENCE"
    assert assertion_scope_request(changed, 4) == request
    assert assertion_review_request(changed, 4) != assertion_review_request(scope_messages, 4)


@pytest.mark.parametrize("mutation", ["omitted", "duplicate", "reordered", "foreign", "verdict"])
def test_scope_plan_requires_complete_original_order_and_has_no_truth_verdict(
    scope_messages: list[dict], mutation: str
) -> None:
    raw = scope_plan(scope_messages)
    validate_assertion_scope(AssertionScopePlan.model_validate(raw), scope_messages, 4)
    if mutation == "omitted":
        raw["questions"].pop()
    elif mutation == "duplicate":
        raw["questions"][1] = raw["questions"][0]
    elif mutation == "reordered":
        raw["questions"].reverse()
    elif mutation == "foreign":
        raw["questions"][0]["claim_source_id"] = "a6-content-0"
    else:
        raw["questions"][0]["status"] = "supported"
    with pytest.raises(ValueError, match=r"fragment|Extra inputs"):
        validate_assertion_scope(AssertionScopePlan.model_validate(raw), scope_messages, 4)


def test_planner_questions_do_not_change_original_assertions_evidence_or_wire_verdicts(
    scope_messages: list[dict],
) -> None:
    plan = scope_plan(scope_messages)
    plain = assertion_review_request(scope_messages, 4)
    advised = assertion_review_request(scope_messages, 4, plan)
    payload = json.loads(advised[-1]["content"])
    assert payload.pop("independent_scope_questions") == plan
    assert payload == json.loads(plain[-1]["content"])
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    assert stage_response_format(config, plain) == stage_response_format(config, advised)
    assert "PublicFactQuote" not in json.dumps(AssertionScopePlan.model_json_schema())


@pytest.mark.parametrize("count", [0, 143, 256])
def test_scope_wire_and_post_validator_keep_every_original_fragment(count: int) -> None:
    messages = [
        {"role": "user", "content": "Inspect the project."},
        {"role": "assistant", "content": "\n".join(f"Check item_{i} next." for i in range(count))},
    ]
    request = assertion_scope_request(messages, 1)
    payload = json.loads(request[-1]["content"])
    plan = {
        "questions": [
            {
                "claim_source_id": row["source_id"],
                "scope": "unclear",
                "verification_question": "Does this fragment assert a completed observation or propose a check?",
            }
            for row in payload["scope_assertions"]
        ]
    }
    validate_assertion_scope(parse_stage_record(AssertionScopePlan, json.dumps(plan)), messages, 1)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    questions = stage_response_format(config, request)["json_schema"]["schema"]["properties"][
        "questions"
    ]
    assert questions["minItems"] == questions["maxItems"] == count
    assert questions["items"] is False
    positions = questions.get("prefixItems", [])
    assert [row["properties"]["claim_source_id"]["const"] for row in positions] == [
        row["source_id"] for row in payload["scope_assertions"]
    ]
    assert all(
        row["properties"]["scope"]["enum"]
        == ["general_or_exclusive", "bounded_or_local", "unclear"]
        for row in positions
    )
    if not count:
        assert "prefixItems" not in questions


def test_scope_planner_rejects_excess_scope_before_inference() -> None:
    messages = [
        {"role": "user", "content": "Inspect the project."},
        {"role": "assistant", "content": "\n".join(f"Check item_{i} next." for i in range(257))},
    ]
    with pytest.raises(ValueError, match="complete assessment limit"):
        assertion_scope_request(messages, 1)


@pytest.mark.parametrize("index", [None, -1, 0, 100])
def test_scope_planner_requires_an_actual_causal_assistant_boundary(
    scope_messages: list[dict], index: int | None
) -> None:
    with pytest.raises(ValueError, match="per-message assistant scope"):
        assertion_scope_request(scope_messages, index)
