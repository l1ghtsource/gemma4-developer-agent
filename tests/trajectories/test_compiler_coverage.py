import json
from copy import deepcopy

import pytest

from gemma4_agent.trajectories.assertion_review import (
    AssertionAssessment,
    AssertionReview,
    validate_compiler_coverage,
)
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualInventory,
    FactualRejection,
    PublicFactQuote,
    SupportedPublicFact,
    indexed_assertions,
)
from gemma4_agent.trajectories.factual_stage import factual_stage_observations


@pytest.fixture
def coverage_messages() -> list[dict]:
    return [
        {"role": "system", "content": "Declared synthetic coverage fixture."},
        {"role": "user", "content": "Inspect the command output."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "fixture-call",
                    "function": {
                        "name": "run_command",
                        "arguments": json.dumps({"command": "printf fixture-output"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "name": "run_command",
            "tool_call_id": "fixture-call",
            "content": json.dumps(
                {"status": "ok", "stdout": "fixture-output", "stderr": "", "exit_code": 0}
            ),
        },
        {
            "role": "assistant",
            "content": "The command reported exit code 0. Check the source next.",
        },
    ]


@pytest.fixture
def coverage_review() -> AssertionReview:
    return AssertionReview(
        assessments=[
            AssertionAssessment(
                claim_source_id="a4-content-0",
                status="supported",
                evidence=[PublicFactQuote(message_index=3, source_id="m3-s3")],
                explanation="The declared synthetic result contains numeric exit code zero.",
            ),
            AssertionAssessment(
                claim_source_id="a4-content-1",
                status="nonfactual",
                evidence=[],
                explanation="This is a proposed future action, with no reported outcome.",
            ),
        ]
    )


@pytest.fixture
def coverage_inventory() -> FactualInventory:
    return FactualInventory(
        claims=[
            FactualClaim(
                message_index=4,
                claim_source_id="a4-content-0",
                evidence_indices=[3],
                kind="tool_exit",
                source_quote="",
                function_name="",
                expected_posonly=[],
                expected_regular=[],
                expected_kwonly=[],
                expected_exit_code=0,
                expected_test_counts={},
                expected_failed_ids=[],
            )
        ],
        extraction_notes="Declared synthetic metadata only; no command was executed.",
    )


def store_review(directory, review: AssertionReview) -> None:
    stage = directory / "assertion-review"
    stage.mkdir()
    (stage / "answer.txt").write_text(review.model_dump_json())


@pytest.mark.parametrize(
    "omission", ["empty", "duplicate_other", "wrong_identity", "wrong_message"]
)
def test_supported_fragment_cannot_be_omitted_or_replaced_by_another_selector(
    coverage_messages, coverage_review, coverage_inventory, omission
):
    if omission == "empty":
        coverage_inventory.claims = []
    elif omission == "duplicate_other":
        coverage_inventory.claims[0].claim_source_id = "a4-content-1"
        coverage_inventory.claims *= 2
    elif omission == "wrong_identity":
        coverage_inventory.claims[0].claim_source_id = "a99-content-0"
    else:
        coverage_inventory.claims[0].message_index = 2
    with pytest.raises(ValueError, match="omitted independently supported fragments"):
        validate_compiler_coverage(coverage_inventory, coverage_review, coverage_messages, 4)


def test_probe_and_nonfactual_plan_keep_original_bytes_and_stage_acceptance(
    tmp_path, coverage_messages, coverage_review, coverage_inventory
):
    store_review(tmp_path, coverage_review)
    before = (
        deepcopy(coverage_messages),
        coverage_review.model_dump(),
        coverage_inventory.model_dump(),
    )
    result = factual_stage_observations(
        coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
    )
    assert result["observations"] == [{"exit_code": 0}]
    assert (
        coverage_messages,
        coverage_review.model_dump(),
        coverage_inventory.model_dump(),
    ) == before


def test_empty_compiler_with_supported_independent_assessment_is_technical_failure(
    tmp_path, coverage_messages, coverage_review, coverage_inventory
):
    store_review(tmp_path, coverage_review)
    coverage_inventory.claims = []
    with pytest.raises(ValueError, match="Main factual compiler omitted") as error:
        factual_stage_observations(
            coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
        )
    assert not isinstance(error.value, FactualRejection)


def test_nonprobeable_support_counts_without_converting_it_to_a_probe(
    tmp_path, coverage_messages, coverage_review, coverage_inventory
):
    coverage_messages[4]["content"] = "The visible output is fixture-output. Check the source next."
    coverage_inventory.claims = []
    coverage_inventory.supported_nonprobeable = [
        SupportedPublicFact(
            message_index=4,
            claim_source_id="a4-content-0",
            evidence=[PublicFactQuote(message_index=3, source_id="m3-s1")],
            derivation="The declared synthetic command output contains the stated literal string.",
        )
    ]
    coverage_review.assessments[0].evidence[0].source_id = "m3-s1"
    store_review(tmp_path, coverage_review)
    result = factual_stage_observations(
        coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
    )
    assert not result["claims"]
    assert len(result["supported_nonprobeable"]) == 1


@pytest.mark.parametrize(
    "text",
    ["Check the source next.", "I will check exit code 0 next.", "Could the value be missing?"],
)
def test_nonfactual_intentions_and_questions_do_not_need_factual_entries(
    tmp_path, coverage_messages, coverage_inventory, text
):
    coverage_messages[4]["content"] = text
    review = AssertionReview(
        assessments=[
            AssertionAssessment(
                claim_source_id=row["source_id"],
                status="nonfactual",
                evidence=[],
                explanation="Declared synthetic intention or question; no observed outcome asserted.",
            )
            for row in indexed_assertions(coverage_messages)
        ]
    )
    coverage_inventory.claims = []
    store_review(tmp_path, review)
    assert not factual_stage_observations(
        coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
    )["claims"]


@pytest.mark.parametrize("status", ["contradicted", "unestablished"])
def test_independent_semantic_refusal_remains_a_veto_before_missing_compiler_coverage(
    tmp_path, coverage_messages, coverage_review, coverage_inventory, status
):
    coverage_review.assessments[0].status = status
    coverage_inventory.claims = []
    store_review(tmp_path, coverage_review)
    with pytest.raises(FactualRejection, match="Independent assertion review refused"):
        factual_stage_observations(
            coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
        )


def test_wrong_compiled_exit_remains_a_deterministic_refusal(
    tmp_path, coverage_messages, coverage_review, coverage_inventory
):
    coverage_messages[4]["content"] = "The command reported exit code 1. Check the source next."
    coverage_inventory.claims[0].expected_exit_code = 1
    store_review(tmp_path, coverage_review)
    with pytest.raises(FactualRejection, match="exit-code claim contradicts"):
        factual_stage_observations(
            coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
        )


@pytest.mark.parametrize("status", ["supported", "nonfactual"])
def test_explicit_main_refusal_remains_a_veto(
    tmp_path, coverage_messages, coverage_review, coverage_inventory, status
):
    coverage_inventory.claims = []
    coverage_inventory.unsupported_claim_ids = ["a4-content-0"]
    coverage_review.assessments[0].status = status
    store_review(tmp_path, coverage_review)
    with pytest.raises(FactualRejection, match="unsupported factual claims"):
        factual_stage_observations(
            coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
        )


@pytest.mark.parametrize("mutation", ["missing", "reordered", "future_evidence", "no_evidence"])
def test_coverage_never_bypasses_complete_independent_review_validation(
    coverage_messages, coverage_review, coverage_inventory, mutation
):
    if mutation == "missing":
        coverage_review.assessments.pop()
    elif mutation == "reordered":
        coverage_review.assessments.reverse()
    elif mutation == "future_evidence":
        coverage_review.assessments[0].evidence[0].message_index = 4
    else:
        coverage_review.assessments[0].evidence = []
    with pytest.raises(ValueError, match=r"fragment|evidence|source|message|range"):
        validate_compiler_coverage(coverage_inventory, coverage_review, coverage_messages, 4)


def test_profile_without_independent_review_retains_legacy_empty_inventory_path(
    tmp_path, coverage_messages, coverage_inventory
):
    coverage_inventory.claims = []
    assert not factual_stage_observations(
        coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=False
    )["claims"]


@pytest.mark.parametrize("represent_second", [False, True])
def test_one_supported_fragment_cannot_cover_a_different_supported_fragment(
    tmp_path, coverage_messages, coverage_review, coverage_inventory, represent_second
):
    coverage_messages[4]["content"] = (
        "The command reported exit code 0. The output is fixture-output."
    )
    coverage_review.assessments[1].status = "supported"
    coverage_review.assessments[1].evidence = [PublicFactQuote(message_index=3, source_id="m3-s1")]
    coverage_review.assessments[
        1
    ].explanation = "The declared synthetic output shows this exact literal string."
    if represent_second:
        coverage_inventory.supported_nonprobeable = [
            SupportedPublicFact(
                message_index=4,
                claim_source_id="a4-content-1",
                evidence=[PublicFactQuote(message_index=3, source_id="m3-s1")],
                derivation="The declared synthetic output shows this exact literal string.",
            )
        ]
    else:
        coverage_inventory.claims *= 2
    store_review(tmp_path, coverage_review)
    if represent_second:
        factual_stage_observations(
            coverage_inventory, coverage_messages, tmp_path, message_index=4, assertion_review=True
        )
    else:
        with pytest.raises(ValueError, match="a4-content-1"):
            factual_stage_observations(
                coverage_inventory,
                coverage_messages,
                tmp_path,
                message_index=4,
                assertion_review=True,
            )


def test_selector_coverage_does_not_prove_an_unobserved_revision(
    coverage_messages, coverage_review, coverage_inventory
):
    coverage_messages[4]["content"] = (
        "At the supplied revision, the command reported exit code 0. Check the source next."
    )
    # The deliberately fallible synthetic assessment supplies no revision identity.
    # This guard proves selector representation only; it cannot establish that clause.
    validate_compiler_coverage(coverage_inventory, coverage_review, coverage_messages, 4)
