import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from gemma4_agent.trajectories.assertion_review import (
    AssertionAssessment,
    AssertionReview,
    validate_compiler_coverage,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.execution_facts import bind_completed_result_sources
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualInventory,
    FactualRejection,
    PublicFactQuote,
    SupportedPublicFact,
    factual_request,
    indexed_assertions,
    indexed_public_evidence,
    validate_fact,
)
from gemma4_agent.trajectories.factual_compilation import (
    FactualCompilation,
    complete_compilation_request,
    parse_factual_inventory,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def compilation_config() -> CollectionConfig:
    return CollectionConfig.model_construct(structured_output="json_schema")


@pytest.fixture
def compilation_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "fixture policy"},
        {"role": "user", "content": "Check the exit status."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "actual-1",
                    "type": "function",
                    "function": {"name": "run_command", "arguments": '{"command":"false"}'},
                }
            ],
        },
        {
            "role": "tool",
            "name": "run_command",
            "tool_call_id": "actual-1",
            "content": json.dumps({"stdout": "observed text", "stderr": "", "exit_code": 1}),
        },
        {"role": "assistant", "content": "The command exited with code 1. I will check again."},
    ]


@pytest.fixture
def compiled_value() -> dict[str, Any]:
    claim = FactualClaim(
        message_index=4,
        claim_source_id="a4-content-0",
        evidence_indices=[1, 3],
        kind="tool_exit",
        source_quote="The command exited with code 1.",
        execution_source_id="m3-command",
        source_message_index=3,
        function_name="",
        expected_posonly=[],
        expected_regular=[],
        expected_kwonly=[],
        expected_exit_code=1,
        expected_test_counts={},
        expected_failed_ids=[],
    )
    return {
        "compiled_assertions": [
            {
                "claim_source_id": "a4-content-0",
                "disposition": "probe",
                "claims": [claim.model_dump()],
                "fact": None,
            },
            {"claim_source_id": "a4-content-1", "disposition": "nonfactual"},
        ],
        "extraction_notes": "A numeric exit assertion and a separate future intention.",
    }


def compiled_schema(config: CollectionConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
    request = complete_compilation_request(
        config, factual_request("fixture", messages, "policy", message_index=4)
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    assert (
        json.loads(request[-1]["content"])["output_schema"]
        == FactualCompilation.model_json_schema()
    )
    Draft202012Validator.check_schema(schema)
    return schema


def test_complete_wire_and_projection_preserve_values_and_original_messages(
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    original = deepcopy(compilation_messages)
    Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).validate(
        compiled_value
    )
    inventory = parse_factual_inventory(
        json.dumps(compiled_value),
        compilation_messages,
        message_index=4,
        complete_compilation=True,
    )
    assert inventory.claims[0].expected_exit_code == 1
    assert inventory.unsupported_claim_ids == []
    assert inventory.supported_nonprobeable == []
    assert validate_fact(inventory.claims[0], compilation_messages)["exit_code"] == 1
    assert compilation_messages == original


@pytest.mark.parametrize("change", ["omit", "duplicate", "reorder", "unknown"])
def test_wire_and_parser_refuse_missing_or_changed_fragment_coverage(
    change: str,
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    entries = compiled_value["compiled_assertions"]
    if change == "omit":
        entries.pop(0)
    elif change == "duplicate":
        entries.append(deepcopy(entries[0]))
    elif change == "reorder":
        entries.reverse()
    else:
        entries[1]["claim_source_id"] = "a4-content-99"
    assert list(
        Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).iter_errors(
            compiled_value
        )
    )
    with pytest.raises(ValueError, match="omitted, duplicated or reordered"):
        parse_factual_inventory(
            json.dumps(compiled_value),
            compilation_messages,
            message_index=4,
            complete_compilation=True,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("message_index", 2), ("claim_source_id", "a4-content-1"), ("claim_quote", "changed")],
)
def test_parser_refuses_body_that_borrows_another_fragment(
    field: str,
    value: Any,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    compiled_value["compiled_assertions"][0]["claims"][0][field] = value
    with pytest.raises(ValueError, match="original fragment identity"):
        parse_factual_inventory(
            json.dumps(compiled_value),
            compilation_messages,
            message_index=4,
            complete_compilation=True,
        )


@pytest.mark.parametrize("disposition", ["unsupported", "nonfactual"])
def test_refusal_and_nonfactual_are_distinct_without_factual_evidence_credit(
    disposition: str,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    compiled_value["compiled_assertions"][0] = {
        "claim_source_id": "a4-content-0",
        "disposition": disposition,
    }
    inventory = parse_factual_inventory(
        json.dumps(compiled_value),
        compilation_messages,
        message_index=4,
        complete_compilation=True,
    )
    assert inventory.claims == []
    assert inventory.supported_nonprobeable == []
    assert inventory.unsupported_claim_ids == (
        ["a4-content-0"] if disposition == "unsupported" else []
    )
    source = next(
        row for row in indexed_public_evidence(compilation_messages) if row["message_index"] == 3
    )
    evidence = PublicFactQuote(
        message_index=3, source_id=source["source_id"], first_line=1, last_line=1
    )
    review = AssertionReview(
        assessments=[
            AssertionAssessment(
                claim_source_id="a4-content-0",
                status="supported",
                evidence=[evidence],
                explanation="The actual result provides the numeric exit code.",
            ),
            AssertionAssessment(
                claim_source_id="a4-content-1",
                status="nonfactual",
                evidence=[],
                explanation="This is an intention to perform a later action.",
            ),
        ]
    )
    with pytest.raises(ValueError, match="omitted independently supported fragments"):
        validate_compiler_coverage(inventory, review, compilation_messages, 4)


def test_structured_support_keeps_original_citation_and_derivation(
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    source = next(
        row for row in indexed_public_evidence(compilation_messages) if row["message_index"] == 3
    )
    fact = SupportedPublicFact(
        message_index=4,
        claim_source_id="a4-content-0",
        evidence=[
            PublicFactQuote(
                message_index=3, source_id=source["source_id"], first_line=1, last_line=1
            )
        ],
        derivation="The earlier completed command result supplies the observed exit status.",
    )
    compiled_value["compiled_assertions"][0] = {
        "claim_source_id": "a4-content-0",
        "disposition": "supported_nonprobeable",
        "fact": fact.model_dump(),
    }
    Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).validate(
        compiled_value
    )
    inventory = parse_factual_inventory(
        json.dumps(compiled_value), compilation_messages, message_index=4, complete_compilation=True
    )
    assert inventory.supported_nonprobeable == [fact]


def test_asserted_wrong_exit_stays_wire_valid_and_deterministically_rejected(
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    observation = json.loads(compilation_messages[3]["content"])
    observation["exit_code"] = 0
    compilation_messages[3]["content"] = json.dumps(observation)
    Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).validate(
        compiled_value
    )
    inventory = parse_factual_inventory(
        json.dumps(compiled_value), compilation_messages, message_index=4, complete_compilation=True
    )
    assert inventory.claims[0].expected_exit_code == 1
    with pytest.raises(FactualRejection):
        validate_fact(inventory.claims[0], compilation_messages)
    compiled_value["compiled_assertions"][0]["claims"][0]["expected_exit_code"] = 0
    assert list(
        Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).iter_errors(
            compiled_value
        )
    )


def test_multiple_probes_can_represent_one_original_fragment(
    compilation_messages: list[dict[str, Any]], compiled_value: dict[str, Any]
) -> None:
    claims = compiled_value["compiled_assertions"][0]["claims"]
    claims.append(deepcopy(claims[0]))
    inventory = parse_factual_inventory(
        json.dumps(compiled_value), compilation_messages, message_index=4, complete_compilation=True
    )
    assert len(inventory.claims) == 2
    assert [claim.claim_source_id for claim in inventory.claims] == ["a4-content-0"] * 2


def test_mixed_fragment_keeps_both_probe_and_supported_explanation(
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    source = next(
        row for row in indexed_public_evidence(compilation_messages) if row["message_index"] == 3
    )
    fact = SupportedPublicFact(
        message_index=4,
        claim_source_id="a4-content-0",
        evidence=[
            PublicFactQuote(
                message_index=3, source_id=source["source_id"], first_line=1, last_line=1
            )
        ],
        derivation="Original evidence metadata for the same fragment, not a second assertion.",
    )
    compiled_value["compiled_assertions"][0]["fact"] = fact.model_dump()
    Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).validate(
        compiled_value
    )
    inventory = parse_factual_inventory(
        json.dumps(compiled_value), compilation_messages, message_index=4, complete_compilation=True
    )
    assert len(inventory.claims) == 1
    assert inventory.supported_nonprobeable == [fact]


def test_legacy_inventory_is_only_allowed_in_legacy_profile(
    compilation_messages: list[dict[str, Any]],
) -> None:
    legacy = FactualInventory(claims=[], extraction_notes="fixture")
    assert (
        parse_factual_inventory(
            legacy.model_dump_json(),
            compilation_messages,
            message_index=4,
            complete_compilation=False,
        )
        == legacy
    )
    with pytest.raises(ValidationError):
        parse_factual_inventory(
            legacy.model_dump_json(),
            compilation_messages,
            message_index=4,
            complete_compilation=True,
        )


def test_complete_request_does_not_grant_unstructured_fallback(
    compilation_config: CollectionConfig, compilation_messages: list[dict[str, Any]]
) -> None:
    compilation_config.structured_output = "json_object"
    with pytest.raises(ValueError, match="bound JSON schema"):
        complete_compilation_request(
            compilation_config,
            factual_request("fixture", compilation_messages, "policy", message_index=4),
        )


@pytest.mark.parametrize(
    "kind",
    [
        "python_expression",
        "python_signature",
        "tool_exit",
        "pytest_summary",
        "same_failed_ids",
        "python_prefix_order",
    ],
)
def test_exception_result_field_is_closed_for_other_probe_types(kind: str) -> None:
    variant = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "const": kind},
            "execution_source_id": {"type": "string"},
        },
    }
    before = deepcopy(variant)
    bound = bind_completed_result_sources(variant, [], "The original assertion")
    assert variant == before
    schema = {"anyOf": bound}
    validator = Draft202012Validator(schema)
    validator.validate({"kind": kind, "execution_source_id": ""})
    assert list(validator.iter_errors({"kind": kind, "execution_source_id": "m3-command"}))


def test_empty_original_scope_has_no_invented_fragment(
    compilation_config: CollectionConfig, compilation_messages: list[dict[str, Any]]
) -> None:
    compilation_messages[4]["content"] = ""
    assert not [r for r in indexed_assertions(compilation_messages) if r["message_index"] == 4]
    value = {"compiled_assertions": [], "extraction_notes": "No indexed original fragments."}
    Draft202012Validator(compiled_schema(compilation_config, compilation_messages)).validate(value)
    assert (
        parse_factual_inventory(
            json.dumps(value), compilation_messages, message_index=4, complete_compilation=True
        ).claims
        == []
    )


@pytest.mark.parametrize("count", [128, 129, 143, 256])
def test_complete_projection_retains_every_refused_fragment_up_to_scope_limit(
    count: int, compilation_messages: list[dict[str, Any]]
) -> None:
    compilation_messages[4]["content"] = "\n".join(
        f"The original assertion number {i} is unestablished." for i in range(count)
    )
    identifiers = [
        row["source_id"]
        for row in indexed_assertions(compilation_messages)
        if row["message_index"] == 4
    ]
    value = {
        "compiled_assertions": [
            {"claim_source_id": identifier, "disposition": "unsupported"}
            for identifier in identifiers
        ],
        "extraction_notes": "Every original fragment is explicitly refused.",
    }
    inventory = parse_factual_inventory(
        json.dumps(value), compilation_messages, message_index=4, complete_compilation=True
    )
    assert inventory.unsupported_claim_ids == identifiers
    assert len(inventory.unsupported_claim_ids) == count
    if count > 128:
        with pytest.raises(ValidationError):
            FactualInventory.model_validate(inventory.model_dump())


def test_large_scope_keeps_expanded_decoder_grammar_out_of_prompt_context(
    compilation_config: CollectionConfig, compilation_messages: list[dict[str, Any]]
) -> None:
    compilation_messages[4]["content"] = "\n".join(
        f"I will inspect source item number {i}." for i in range(143)
    )
    request = complete_compilation_request(
        compilation_config,
        factual_request("fixture", compilation_messages, "policy", message_index=4),
    )
    payload = json.loads(request[-1]["content"])
    wire = stage_response_format(compilation_config, request)["json_schema"]["schema"]
    assert payload["output_schema"] == FactualCompilation.model_json_schema()
    assert len(wire["properties"]["compiled_assertions"]["prefixItems"]) == 143
    assert len(json.dumps(payload["output_schema"])) < len(json.dumps(wire))


def test_complete_request_refuses_scope_larger_than_independent_review_limit(
    compilation_config: CollectionConfig, compilation_messages: list[dict[str, Any]]
) -> None:
    compilation_messages[4]["content"] = "\n".join(
        f"I will inspect source item number {i}." for i in range(257)
    )
    with pytest.raises(ValueError, match="exceeds the fragment limit"):
        complete_compilation_request(
            compilation_config,
            factual_request("fixture", compilation_messages, "policy", message_index=4),
        )


@pytest.mark.parametrize("disposition", ["unsupported", "nonfactual"])
def test_current_nonprobe_fragment_cannot_borrow_an_earlier_assertions_probe(
    disposition: str,
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiled_value: dict[str, Any],
) -> None:
    compilation_messages.append({"role": "assistant", "content": "The serializer uses a cache."})
    request = complete_compilation_request(
        compilation_config,
        factual_request("fixture", compilation_messages, "policy", message_index=5),
    )
    schema = stage_response_format(compilation_config, request)["json_schema"]["schema"]
    validator = Draft202012Validator(schema)
    value = {
        "compiled_assertions": [{"claim_source_id": "a5-content-0", "disposition": disposition}],
        "extraction_notes": "Format metadata only; no factual acceptance established.",
    }
    validator.validate(value)
    variants = schema["properties"]["compiled_assertions"]["prefixItems"][0]["anyOf"]
    assert {row["properties"]["disposition"]["const"] for row in variants} == {
        "unsupported",
        "nonfactual",
        "supported_nonprobeable",
    }
    prior = deepcopy(compiled_value["compiled_assertions"][0])
    prior["claim_source_id"] = "a5-content-0"
    prior["claims"][0].update(message_index=5, claim_source_id="a5-content-0")
    value["compiled_assertions"] = [prior]
    assert list(validator.iter_errors(value))


@pytest.fixture
def compiler_scope_plan() -> dict[str, Any]:
    return {
        "questions": [
            {
                "claim_source_id": "a4-content-0",
                "scope": "bounded_or_local",
                "verification_question": "Does the stated command have the originally asserted exit status?",
            },
            {
                "claim_source_id": "a4-content-1",
                "scope": "bounded_or_local",
                "verification_question": "Does this future intention assert any already observed result?",
            },
        ]
    }


def test_compiler_receives_fallible_scope_questions_without_changing_decoder_bindings(
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiler_scope_plan: dict[str, Any],
) -> None:
    request = factual_request("fixture", compilation_messages, "policy", message_index=4)
    original = deepcopy(request)
    plan_original = deepcopy(compiler_scope_plan)
    plain = complete_compilation_request(compilation_config, request)
    planned = complete_compilation_request(compilation_config, request, compiler_scope_plan)
    assert json.loads(planned[-1]["content"])["independent_scope_questions"] == compiler_scope_plan
    assert stage_response_format(compilation_config, planned) == stage_response_format(
        compilation_config, plain
    )
    assert request == original
    assert compiler_scope_plan == plan_original


@pytest.mark.parametrize("change", ["omit", "reorder", "duplicate", "assessment", "verdict"])
def test_compiler_refuses_changed_scope_selectors_or_judgment_fields(
    change: str,
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiler_scope_plan: dict[str, Any],
) -> None:
    questions = compiler_scope_plan["questions"]
    if change == "omit":
        questions.pop()
    elif change == "reorder":
        questions.reverse()
    elif change == "duplicate":
        questions.append(deepcopy(questions[0]))
    elif change == "assessment":
        compiler_scope_plan["assessments"] = [{"status": "supported"}]
    else:
        questions[0]["status"] = "supported"
    with pytest.raises(
        ValueError, match=r"Compiler scope questions|Extra inputs are not permitted"
    ):
        complete_compilation_request(
            compilation_config,
            factual_request("fixture", compilation_messages, "policy", message_index=4),
            compiler_scope_plan,
        )


@pytest.mark.parametrize("independent", [False, True])
def test_producer_and_auditor_share_scope_questions_and_bound_coverage_requirements(
    independent: bool,
    compilation_config: CollectionConfig,
    compilation_messages: list[dict[str, Any]],
    compiler_scope_plan: dict[str, Any],
    compiled_value: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from gemma4_agent.trajectories import assertion_review, factual_stage

    requests = []
    review_calls = []

    async def call_review(*args: Any, **kwargs: Any) -> dict[str, Any]:
        review_calls.append("producer")
        stage = args[2]
        stage.mkdir(parents=True)
        (stage / "answer.txt").write_text(
            json.dumps(
                {
                    "assessments": [
                        {
                            "claim_source_id": row["source_id"],
                            "status": "supported" if index == 0 else "nonfactual",
                            "evidence": [],
                            "explanation": "ASSESSMENT_EXPLANATION_WITHHELD",
                        }
                        for index, row in enumerate(indexed_assertions(compilation_messages))
                    ]
                }
            )
        )
        return compiler_scope_plan

    def audit_review(*args: Any, **kwargs: Any) -> dict[str, Any]:
        review_calls.append("auditor")
        return compiler_scope_plan

    answer = (
        json.dumps(compiled_value)
        if independent
        else FactualInventory(claims=[], extraction_notes="Legacy fixture").model_dump_json()
    )

    async def call_grounded(
        config: Any, request: Any, *args: Any, **kwargs: Any
    ) -> tuple[str, dict[str, bool]]:
        requests.append(request)
        return answer, {"usage_complete": True}

    def audit_grounded(config: Any, request: Any, *args: Any, **kwargs: Any) -> str:
        requests.append(request)
        return answer

    monkeypatch.setattr(assertion_review, "call_assertion_review", call_review)
    monkeypatch.setattr(assertion_review, "audit_assertion_review", audit_review)
    monkeypatch.setattr(factual_stage, "call_grounded_stage", call_grounded)
    monkeypatch.setattr(factual_stage, "audit_grounded_stage", audit_grounded)
    asyncio.run(
        factual_stage.call_factual_stage(
            compilation_config,
            "fixture",
            compilation_messages,
            "policy",
            tmp_path,
            message_index=4,
            assertion_review=independent,
        )
    )
    factual_stage.audit_factual_stage(
        compilation_config,
        "fixture",
        compilation_messages,
        "policy",
        tmp_path,
        message_index=4,
        assertion_review=independent,
    )
    assert requests[0] == requests[1]
    payload = json.loads(requests[0][-1]["content"])
    if independent:
        assert payload["independent_scope_questions"] == compiler_scope_plan
        assert payload["required_factual_disposition_ids"] == ["a4-content-0"]
        assert "ASSESSMENT_EXPLANATION_WITHHELD" not in json.dumps(payload)
        assert review_calls == ["producer", "auditor"]
    else:
        assert "independent_scope_questions" not in payload
        assert review_calls == []


def test_supported_fragment_requires_representation_but_still_allows_explicit_refusal(
    compilation_config, compilation_messages, compiled_value
):
    request = complete_compilation_request(
        compilation_config,
        factual_request("fixture", compilation_messages, "policy", message_index=4),
        required_factual_ids=["a4-content-0"],
    )
    schema = stage_response_format(compilation_config, request)["json_schema"]["schema"]
    validator = Draft202012Validator(schema)
    validator.validate(compiled_value)
    changed = deepcopy(compiled_value)
    changed["compiled_assertions"][0] = {
        "claim_source_id": "a4-content-0",
        "disposition": "nonfactual",
    }
    assert list(validator.iter_errors(changed))
    changed["compiled_assertions"][0]["disposition"] = "unsupported"
    validator.validate(changed)
    assert changed["compiled_assertions"][1]["disposition"] == "nonfactual"


@pytest.mark.parametrize(
    "required", [["invented"], ["a4-content-0", "a4-content-0"], ["a4-content-1", "a4-content-0"]]
)
def test_decoder_coverage_cannot_borrow_or_reorder_another_fragment(
    compilation_config, compilation_messages, required
):
    with pytest.raises(ValueError, match="original fragment order"):
        complete_compilation_request(
            compilation_config,
            factual_request("fixture", compilation_messages, "policy", message_index=4),
            required_factual_ids=required,
        )
