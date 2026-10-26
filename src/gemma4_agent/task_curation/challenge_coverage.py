import json
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.task_curation.behavioral_contract import _check_ref
from gemma4_agent.task_curation.bound_schema import bind_line_ranges
from gemma4_agent.task_curation.contracts import StrictRecord, parse_object
from gemma4_agent.task_curation.coverage import (
    CoverageVerdict,
    InvalidImplementation,
    PropertyCoverage,
    RequirementCoverage,
    audit_coverage,
)
from gemma4_agent.task_curation.evidence import EvidenceRef
from gemma4_agent.task_curation.failures import TechnicalFailure


class SourceChallenge(StrictRecord):
    applicability: Literal["applicable", "not_applicable", "uncertain"]
    source_evidence: list[EvidenceRef]
    reason: str = Field(min_length=1)
    candidate: InvalidImplementation | None


class BaseScenario(StrictRecord):
    status: Literal["identified", "unavailable", "not_applicable", "uncertain"]
    baseline_evidence: EvidenceRef | None
    scenario: str = Field(min_length=1)
    required_behavior: str = Field(min_length=1)
    current_test_coverage: Literal["covered", "gap", "uncertain", "not_applicable"]
    test_evidence: list[EvidenceRef]
    reason: str = Field(min_length=1)


class ChallengedProperty(PropertyCoverage):
    base_scenario: BaseScenario
    constant_from_test: SourceChallenge
    constant_from_base: SourceChallenge
    ignored_dependency_or_effect: SourceChallenge


class ChallengedRequirement(RequirementCoverage):
    properties: list[ChallengedProperty]


class ChallengedCoverageVerdict(CoverageVerdict):
    requirement_findings: list[ChallengedRequirement]


def challenge_schema(catalog: dict[str, dict[str, Any]], count: int) -> dict[str, Any]:
    schema = bind_line_ranges(
        ChallengedCoverageVerdict.model_json_schema(), "test_coverage", catalog
    )
    schema["properties"]["requirement_findings"].update(minItems=count, maxItems=count)
    schema["$defs"]["ChallengedRequirement"]["properties"]["requirement_index"].update(
        maximum=max(0, count - 1)
    )

    def strip(value: Any) -> None:
        if isinstance(value, dict):
            value.pop("minLength", None)
            for child in value.values():
                strip(child)
        elif isinstance(value, list):
            for child in value:
                strip(child)

    strip(schema)
    return schema


def audit_challenges(
    answer: str, catalog: dict[str, dict[str, Any]], count: int
) -> tuple[dict[str, Any], bool]:
    """Apply source-bound challenge vetoes; no candidate implementation is executed."""
    review = ChallengedCoverageVerdict.model_validate(parse_object(answer))
    legacy = review.model_dump()
    for finding in legacy["requirement_findings"]:
        for prop in finding["properties"]:
            for key in (
                "base_scenario",
                "constant_from_test",
                "constant_from_base",
                "ignored_dependency_or_effect",
            ):
                prop.pop(key)
    _, passed = audit_coverage(json.dumps(legacy), catalog, count)
    for finding in review.requirement_findings:
        for prop in finding.properties:
            scenario = prop.base_scenario
            if scenario.baseline_evidence is not None:
                _check_ref(scenario.baseline_evidence, catalog, {"base"})
            for ref in scenario.test_evidence:
                _check_ref(ref, catalog, {"test"})
            if scenario.status == "identified":
                if (
                    scenario.baseline_evidence is None
                    or scenario.current_test_coverage == "not_applicable"
                ):
                    raise TechnicalFailure(
                        "coverage_base_evidence_missing",
                        "Identified base scenario needs base support and coverage assessment",
                    )
                if scenario.current_test_coverage == "covered" and not scenario.test_evidence:
                    raise TechnicalFailure(
                        "coverage_base_test_missing",
                        "Covered base scenario needs current test evidence",
                    )
                passed = passed and scenario.current_test_coverage == "covered"
            elif scenario.status == "uncertain":
                passed = False
            elif scenario.current_test_coverage != "not_applicable" or scenario.test_evidence:
                raise TechnicalFailure(
                    "coverage_base_disposition_invalid",
                    "Absent or inapplicable base scenario cannot claim test coverage",
                )
            for challenge, required_kind in (
                (prop.constant_from_test, "test"),
                (prop.constant_from_base, "base"),
                (prop.ignored_dependency_or_effect, None),
            ):
                if not challenge.source_evidence:
                    raise TechnicalFailure(
                        "coverage_challenge_support_missing",
                        "Every challenge classification needs source evidence",
                    )
                for ref in challenge.source_evidence:
                    _check_ref(ref, catalog, {"issue", "base", "test"})
                if challenge.applicability == "not_applicable":
                    if challenge.candidate is not None:
                        raise TechnicalFailure(
                            "coverage_challenge_disposition_invalid",
                            "Inapplicable challenge must not supply a candidate",
                        )
                    continue
                if challenge.applicability == "uncertain":
                    passed = False
                example = challenge.candidate
                if example is None:
                    if challenge.applicability == "applicable":
                        raise TechnicalFailure(
                            "coverage_challenge_candidate_missing",
                            "Applicable challenge needs a concrete candidate",
                        )
                    continue
                if required_kind is not None and not any(
                    catalog[ref.source]["kind"] == required_kind
                    for ref in challenge.source_evidence
                ):
                    raise TechnicalFailure(
                        "coverage_challenge_origin_invalid",
                        "Constant challenge must cite its declared source kind",
                    )
                if example.test_evidence is not None:
                    _check_ref(example.test_evidence, catalog, {"test"})
                if example.passes_all_current_tests == "no" and example.test_evidence is None:
                    raise TechnicalFailure(
                        "coverage_failure_support_missing",
                        "Rejected challenge needs a failing test citation",
                    )
                passed = (
                    passed
                    and example.violates_required_property
                    and example.passes_all_current_tests == "no"
                )
    return review.model_dump(), passed
