import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import pytest
from jsonschema import Draft202012Validator

from gemma4_agent.trajectories.assertion_language import assertion_grounding_policy
from gemma4_agent.trajectories.assertion_review import (
    AssertionAssessment,
    AssertionReview,
    assertion_review_request,
    require_assertion_acceptance,
    validate_assertion_review,
)
from gemma4_agent.trajectories.assertion_scope import assertion_scope_request
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    FactualInventory,
    FactualRejection,
    PublicFactQuote,
    SupportedPublicFact,
    factual_request,
    indexed_assertions,
    inventory_observations,
    validate_supported_fact,
)
from gemma4_agent.trajectories.factual_compilation import complete_compilation_request
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def grounding_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "PASSIVE_POLICY"},
        {
            "role": "user",
            "content": "The report says client initialization requests a token.\nPlease defer it.",
        },
        {
            "role": "assistant",
            "content": "UNTRUSTED_DISCOURSE",
            "tool_calls": [
                {
                    "id": "read",
                    "function": {"name": "read_file", "arguments": '{"path":"client.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "name": "read_file",
            "tool_call_id": "read",
            "content": json.dumps({"content": "def initialize(self):\n    self.token = request()"}),
        },
        {
            "role": "assistant",
            "reasoning_content": "Perhaps initialization uses a cache; inspect it.",
            "content": "Let me search for the option.",
            "tool_calls": [
                {
                    "id": "pending",
                    "function": {"name": "run_command", "arguments": "PENDING_ARGUMENTS"},
                }
            ],
        },
        {"role": "tool", "content": "FUTURE_OBSERVATION"},
    ]


@pytest.fixture
def grounding_config() -> CollectionConfig:
    return CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )


@pytest.mark.parametrize(
    "text",
    [
        "The issue reports token acquisition during initialization.",
        "The source caches every request.",
        "Perhaps the initializer uses a cache; check it.",
        "Could the initializer cache the request?",
        "I will inspect initialization, then run a probe.",
        "Let me execute the proposed search.",
        "I remember an upstream fix in revision abc123.",
        "I will remove the cache because initialization always requests a token.",
    ],
)
def test_main_and_assessor_keep_all_original_language_without_probe_metadata(
    grounding_messages: list[dict[str, Any]], text: str
) -> None:
    grounding_messages[4]["content"] = text
    original = deepcopy(grounding_messages)
    raw = [row for row in indexed_assertions(original) if row["message_index"] == 4]
    main = factual_request("Original issue", grounding_messages, "MAIN_POLICY", message_index=4)
    independent = assertion_review_request(grounding_messages, 4)
    expected = [{key: row[key] for key in ["source_id", "message_index", "text"]} for row in raw]
    assert json.loads(main[-1]["content"])["indexed_assertions"] == expected
    assert json.loads(independent[-1]["content"])["assertions"] == expected
    assert "eligible_kinds" not in json.dumps([main, independent])
    assert all(
        request[0]["content"].endswith(assertion_grounding_policy())
        for request in [main, independent]
    )
    assert main[0]["content"].startswith("MAIN_POLICY\n\n")
    assert grounding_messages == original


def test_new_instructions_add_no_evidence_or_pending_action_to_independent_assessment(
    grounding_messages: list[dict[str, Any]],
) -> None:
    payload = json.loads(assertion_review_request(grounding_messages, 4)[-1]["content"])
    assert "The report says" in json.dumps(payload["evidence_sources"])
    assert "self.token = request()" in json.dumps(payload["evidence_sources"])
    assert all(row["message_index"] < 4 for row in payload["evidence_sources"])
    assert "UNTRUSTED_DISCOURSE" not in json.dumps(payload["evidence_sources"])
    assert "UNTRUSTED_DISCOURSE" in json.dumps(payload["prior_assistant_scope_context"])
    assert "PENDING_ARGUMENTS" not in json.dumps(payload)
    assert "FUTURE_OBSERVATION" not in json.dumps(payload)
    scope = json.loads(assertion_scope_request(grounding_messages, 4)[-1]["content"])
    assert "The report says" not in json.dumps(scope)
    assert "self.token = request()" not in json.dumps(scope)


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize(
    "text", ["The command exited with code 7.", "The source caches all requests."]
)
def test_decoder_recomputes_probe_availability_instead_of_trusting_visible_metadata(
    grounding_messages: list[dict[str, Any]],
    grounding_config: CollectionConfig,
    complete: bool,
    text: str,
) -> None:
    grounding_messages[4]["content"] = text
    request = factual_request("Issue", grounding_messages, "POLICY", message_index=4)
    if complete:
        request = complete_compilation_request(grounding_config, request)
    wire = stage_response_format(grounding_config, request)
    Draft202012Validator.check_schema(wire["json_schema"]["schema"])
    for kinds in [[], ["python_signature"], ["tool_exit"], ["invented_probe"]]:
        changed = deepcopy(request)
        payload = json.loads(changed[-1]["content"])
        for row in payload["indexed_assertions"]:
            row["eligible_kinds"] = kinds
        changed[-1]["content"] = json.dumps(payload)
        assert stage_response_format(grounding_config, changed) == wire


def test_no_probe_still_offers_support_refusal_and_nonfactual_without_forcing_a_verdict(
    grounding_messages: list[dict[str, Any]], grounding_config: CollectionConfig
) -> None:
    grounding_messages[4]["reasoning_content"] = ""
    grounding_messages[4]["content"] = "The issue reports that initialization requests a token."
    assert indexed_assertions(grounding_messages)[-1]["eligible_kinds"] == []
    request = complete_compilation_request(
        grounding_config,
        factual_request("Issue", grounding_messages, "POLICY", message_index=4),
    )
    schema = stage_response_format(grounding_config, request)["json_schema"]["schema"]
    variants = schema["properties"]["compiled_assertions"]["prefixItems"][0]["anyOf"]
    assert {row["properties"]["disposition"]["const"] for row in variants} == {
        "unsupported",
        "nonfactual",
        "supported_nonprobeable",
    }
    review_wire = stage_response_format(
        grounding_config, assertion_review_request(grounding_messages, 4)
    )["json_schema"]["schema"]
    statuses = review_wire["properties"]["assessments"]["prefixItems"][0]["anyOf"]
    assert {row["properties"]["status"]["const"] for row in statuses} == {
        "supported",
        "contradicted",
        "unestablished",
        "nonfactual",
    }


def test_issue_citation_is_available_but_cannot_bypass_mandatory_execution_checks(
    grounding_messages: list[dict[str, Any]],
) -> None:
    grounding_messages[4]["reasoning_content"] = ""
    grounding_messages[4]["content"] = "The command exited with code 7."
    fact = SupportedPublicFact(
        message_index=4,
        claim_source_id="a4-content-0",
        evidence=[PublicFactQuote(message_index=1, source_id="m1-s0", first_line=1, last_line=1)],
        derivation="This synthetic attribution cannot establish an actual numeric command exit.",
    )
    with pytest.raises(ValueError, match="cannot bypass"):
        validate_supported_fact(fact, grounding_messages)


@pytest.mark.parametrize("status", ["unestablished", "contradicted"])
def test_shared_policy_never_overrides_a_raw_independent_veto(
    grounding_messages: list[dict[str, Any]],
    tmp_path: Path,
    status: Literal["unestablished", "contradicted"],
) -> None:
    assertions = json.loads(assertion_review_request(grounding_messages, 4)[-1]["content"])[
        "assertions"
    ]
    review = AssertionReview(
        assessments=[
            AssertionAssessment(
                claim_source_id=row["source_id"],
                status=status,
                evidence=[
                    PublicFactQuote(message_index=1, source_id="m1-s0", first_line=1, last_line=1)
                ],
                explanation="Synthetic fallible refusal remains a refusal despite discourse instructions.",
            )
            for row in assertions
        ]
    )
    validate_assertion_review(review, grounding_messages, 4)
    raw = review.model_dump_json()
    (tmp_path / "answer.txt").write_text(raw)
    with pytest.raises(FactualRejection, match="Independent assertion review refused"):
        require_assertion_acceptance(grounding_messages, tmp_path, message_index=4)
    assert (tmp_path / "answer.txt").read_text() == raw


def test_shared_policy_does_not_override_main_unsupported_disposition(
    grounding_messages: list[dict[str, Any]],
) -> None:
    inventory = FactualInventory(
        claims=[],
        unsupported_claim_ids=["a4-content-0"],
        extraction_notes="Raw refusal is retained.",
    )
    with pytest.raises(FactualRejection, match="unsupported factual claims"):
        inventory_observations(inventory, grounding_messages, message_index=4)


@pytest.mark.parametrize("evidence_index", [2, 5])
def test_support_still_refuses_assistant_and_future_evidence(
    grounding_messages: list[dict[str, Any]], evidence_index: int
) -> None:
    grounding_messages[4]["reasoning_content"] = ""
    grounding_messages[4]["content"] = "The report describes initialization."
    fact = SupportedPublicFact(
        message_index=4,
        claim_source_id="a4-content-0",
        evidence=[PublicFactQuote(message_index=evidence_index, quote="not legitimate evidence")],
        derivation="No added scope instruction licenses this unavailable evidence.",
    )
    with pytest.raises(ValueError, match="future or assistant evidence"):
        validate_supported_fact(fact, grounding_messages)
