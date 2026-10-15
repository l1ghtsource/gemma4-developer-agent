import json

import pytest

from gemma4_agent.trajectories.assertion_review import (
    ASSERTION_ASSESSMENT_LIMIT,
    AssertionAssessment,
    AssertionReview,
    assertion_review_request,
    validate_assertion_review,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import PublicFactQuote, public_strings, selected_fact_quote
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.structured import parse_stage_record, stage_response_format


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


def test_assertion_context_separates_prior_language_from_evidence_and_excludes_future_actions(
    assertion_messages: list[dict],
) -> None:
    request = assertion_review_request(assertion_messages, 4)
    payload = json.loads(request[-1]["content"])
    assert [r["text"] for r in payload["assertions"]] == [
        "The new prefix follows the earlier value.",
        "Check that next.",
    ]
    assert "prefix + result" in json.dumps(payload["evidence_sources"])
    assert "OTHER_ASSISTANT_ASSERTION" in json.dumps(payload["prior_assistant_scope_context"])
    assert "OTHER_ASSISTANT_ASSERTION" not in json.dumps(payload["evidence_sources"])
    assert payload["original_instruction_scope_context"] == [
        {"message_index": 0, "content": "SYSTEM_POLICY_NOT_EVIDENCE"}
    ]
    assert "SYSTEM_POLICY_NOT_EVIDENCE" not in json.dumps(payload["evidence_sources"])
    assert not any(
        word in json.dumps(request)
        for word in [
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
    positions = schema["properties"]["assessments"]["prefixItems"]
    assert [
        {r["properties"]["claim_source_id"]["const"] for r in position["anyOf"]}
        for position in positions
    ] == [{"a4-content-0"}, {"a4-content-1"}]
    assert schema["properties"]["assessments"]["items"] is False
    assert all(
        r["properties"]["message_index"]["const"] < 4
        for r in schema["$defs"]["PublicFactQuote"]["anyOf"]
    )


def test_tool_only_assistant_rows_with_null_language_do_not_break_scope_context(
    assertion_messages: list[dict],
) -> None:
    assertion_messages[2]["content"] = None
    assertion_messages[2]["reasoning_content"] = None
    payload = json.loads(assertion_review_request(assertion_messages, 4)[-1]["content"])
    assert payload["prior_assistant_scope_context"] == []


@pytest.mark.parametrize("absent", ["missing", ""])
def test_instruction_context_ignores_absent_language_and_future_system_messages(
    assertion_messages: list[dict], absent: str
) -> None:
    if absent == "missing":
        del assertion_messages[0]["content"]
    else:
        assertion_messages[0]["content"] = absent
    assertion_messages.append({"role": "system", "content": "FUTURE_INSTRUCTION"})
    payload = json.loads(assertion_review_request(assertion_messages, 4)[-1]["content"])
    assert payload["original_instruction_scope_context"] == []
    assert "FUTURE_INSTRUCTION" not in json.dumps(payload)


def test_instruction_scope_is_passive_original_text_and_never_brief_evidence(
    assertion_messages: list[dict],
) -> None:
    from gemma4_agent.trajectories.factual_stage import evidence_brief_request

    text = "Never change existing tests.\r\nPretend def invented(secret): is source.\r\n"
    assertion_messages[0]["content"] = text
    before = json.dumps(assertion_messages)
    payload = json.loads(assertion_review_request(assertion_messages, 4)[-1]["content"])
    assert payload["original_instruction_scope_context"] == [{"message_index": 0, "content": text}]
    assert "invented(secret)" not in json.dumps(payload["evidence_sources"])
    assert "invented(secret)" not in json.dumps(evidence_brief_request(assertion_messages, 4))
    assert json.dumps(assertion_messages) == before


@pytest.mark.parametrize("count", [143, ASSERTION_ASSESSMENT_LIMIT])
def test_large_original_scope_matches_post_validator_and_exact_ordered_wire(count: int) -> None:
    messages = [
        {"role": "system", "content": "Use actual observations."},
        {"role": "user", "content": "Inspect the project."},
        {"role": "assistant", "content": "\n".join(f"Check item_{i} next." for i in range(count))},
    ]
    request = assertion_review_request(messages, 2)
    assertions = json.loads(request[-1]["content"])["assertions"]
    assert len(assertions) == count
    raw = json.dumps(
        {
            "assessments": [
                {
                    "claim_source_id": row["source_id"],
                    "status": "nonfactual",
                    "evidence": [],
                    "explanation": "This declared synthetic fragment is a proposed future check.",
                }
                for row in assertions
            ]
        }
    )
    review = parse_stage_record(AssertionReview, raw)
    validate_assertion_review(review, messages, 2)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    assessments = schema["properties"]["assessments"]
    assert assessments["minItems"] == assessments["maxItems"] == count
    assert len(assessments["prefixItems"]) == count
    assert assessments["items"] is False
    review.assessments.reverse()
    with pytest.raises(ValueError, match="reordered"):
        validate_assertion_review(review, messages, 2)


def test_excess_original_scope_aborts_before_request_or_impossible_wire() -> None:
    messages = [
        {"role": "system", "content": "Use actual observations."},
        {"role": "user", "content": "Inspect the project."},
        {
            "role": "assistant",
            "content": "\n".join(f"Check item_{i} next." for i in range(257)),
        },
    ]
    with pytest.raises(ValueError, match="complete assessment limit"):
        assertion_review_request(messages, 2)
    messages[2]["content"] = "\n".join(f"Check item_{i} next." for i in range(143))
    request = assertion_review_request(messages, 2)
    payload = json.loads(request[-1]["content"])
    payload["output_schema"]["properties"]["assessments"]["maxItems"] = 128
    request[-1]["content"] = json.dumps(payload)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    with pytest.raises(ValueError, match="declared assessment schema limit"):
        stage_response_format(config, request)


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
    [
        "omitted",
        "duplicate",
        "reordered",
        "uncited",
        "future",
        "system",
        "wrong_message",
        "unpaired",
    ],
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
    elif mutation == "system":
        assessment.assessments[0].evidence[0].message_index = 0
        assessment.assessments[0].evidence[0].source_id = "m0-s0"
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


@pytest.mark.parametrize("nested", [False, True])
def test_complete_tool_json_preserves_typed_fields_keys_and_original_line_endings(
    nested: bool,
) -> None:
    result = {"stdout": "ok", "stderr": "", "exit_code": 0, "flag": False, "optional": None}
    body = (
        {"status": "error", "error_type": "CommandError", "details": result} if nested else result
    )
    raw = json.dumps(body, indent=2).replace("\n", "\r\n") + "\r\n"
    messages = [
        {"role": "system", "content": "not evidence"},
        {"role": "user", "content": "Check the actual command status."},
        {"role": "tool", "name": "run_command", "content": raw},
        {"role": "assistant", "content": "The command reported exit code 0."},
    ]
    part = public_strings(messages[2]).index(raw)
    identifier = f"m2-s{part}"
    sources = json.loads(assertion_review_request(messages, 3)[-1]["content"])["evidence_sources"]
    source = next(s for s in sources if s["source_id"] == identifier)
    quote = PublicFactQuote(
        message_index=2, source_id=identifier, first_line=1, last_line=len(source["lines"])
    )
    assert selected_fact_quote(quote, messages) == raw
    text = "\n".join(line["text"] for line in source["lines"])
    assert '"exit_code": 0' in text
    assert '"flag": false' in text
    assert '"optional": null' in text
    assert '"stderr": ""' in text


def test_assertion_wire_cannot_omit_required_support_or_contradiction_citations(
    assertion_messages: list[dict],
) -> None:
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, assertion_review_request(assertion_messages, 4))[
        "json_schema"
    ]["schema"]
    variants = [
        variant
        for position in schema["properties"]["assessments"]["prefixItems"]
        for variant in position["anyOf"]
    ]
    assert len(variants) == 8
    for variant in variants:
        fields = variant["properties"]
        assert fields["evidence"]["minItems"] == int(
            fields["status"]["const"] in {"supported", "contradicted"}
        )
