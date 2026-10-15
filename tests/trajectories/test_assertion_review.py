import json

import pytest

from gemma4_agent.trajectories.assertion_review import (
    AssertionAssessment,
    AssertionReview,
    assertion_review_request,
    validate_assertion_review,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import PublicFactQuote
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def assertion_messages() -> list[dict]:
    return [
        {"role": "system", "content": "SYSTEM_POLICY_NOT_EVIDENCE"},
        {"role": "user", "content": "Add a prefix before the value."},
        {
            "role": "assistant",
            "content": "OTHER_ASSISTANT_ASSERTION",
            "tool_calls": [{"id": "read", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "read",
            "name": "read_file",
            "content": '{"content":"result = prefix + result"}',
        },
        {
            "role": "assistant",
            "content": "The new prefix follows the earlier value. Check that next.",
            "tool_calls": [
                {
                    "id": "pending",
                    "function": {"name": "run_command", "arguments": "PENDING_ACTION"},
                }
            ],
        },
        {"role": "tool", "content": "FUTURE_RESULT"},
    ]


def test_assertion_context_keeps_exact_targets_but_excludes_other_reasoning_and_judgments(
    assertion_messages: list[dict],
) -> None:
    request = assertion_review_request(assertion_messages, 4)
    payload = json.loads(request[-1]["content"])
    assert [r["text"] for r in payload["assertions"]] == [
        "The new prefix follows the earlier value.",
        "Check that next.",
    ]
    assert "prefix + result" in json.dumps(payload["evidence_sources"])
    assert not any(
        word in json.dumps(request)
        for word in [
            "SYSTEM_POLICY_NOT_EVIDENCE",
            "OTHER_ASSISTANT_ASSERTION",
            "PENDING_ACTION",
            "FUTURE_RESULT",
        ]
    )
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    assert schema["properties"]["assessments"]["minItems"] == 2
    assert schema["properties"]["assessments"]["maxItems"] == 2
    assert {
        r["properties"]["claim_source_id"]["const"]
        for r in schema["properties"]["assessments"]["items"]["anyOf"]
    } == {"a4-content-0", "a4-content-1"}
    assert all(
        r["properties"]["message_index"]["const"] < 4
        for r in schema["$defs"]["PublicFactQuote"]["anyOf"]
    )


@pytest.fixture
def assessment() -> AssertionReview:
    return AssertionReview(
        assessments=[
            AssertionAssessment(
                claim_source_id="a4-content-0",
                status="contradicted",
                evidence=[
                    PublicFactQuote(message_index=3, source_id="m3-s0", first_line=1, last_line=1)
                ],
                explanation="The observed source places the prefix before the prior value.",
            ),
            AssertionAssessment(
                claim_source_id="a4-content-1",
                status="nonfactual",
                evidence=[],
                explanation="This fragment is a proposed future check, with no claimed outcome.",
            ),
        ]
    )


@pytest.mark.parametrize(
    "mutation",
    ["omitted", "duplicate", "reordered", "uncited", "future", "wrong_message", "unpaired"],
)
def test_assertion_review_rejects_missing_scope_and_invented_evidence(
    assertion_messages: list[dict], assessment: AssertionReview, mutation: str
) -> None:
    validate_assertion_review(assessment, assertion_messages, 4)
    if mutation == "omitted":
        assessment.assessments.pop()
    elif mutation == "duplicate":
        assessment.assessments[1] = assessment.assessments[0]
    elif mutation == "reordered":
        assessment.assessments.reverse()
    elif mutation == "uncited":
        assessment.assessments[0].evidence = []
    elif mutation == "future":
        assessment.assessments[0].evidence[0].source_id = "m5-s0"
        assessment.assessments[0].evidence[0].message_index = 5
    elif mutation == "wrong_message":
        assessment.assessments[0].evidence[0].message_index = 1
    else:
        assessment.assessments[0].evidence[0].source_id = "m3-command"
    with pytest.raises(ValueError, match=r"fragment|evidence|source|message|range"):
        validate_assertion_review(assessment, assertion_messages, 4)


def test_assertion_profile_requires_causal_message_scopes() -> None:
    with pytest.raises(ValueError, match="per-message factual scopes"):
        NaturalSettings(independent_assertion_review=True)
    assert NaturalSettings(
        independent_assertion_review=True, factual_review_granularity="message"
    ).independent_assertion_review
