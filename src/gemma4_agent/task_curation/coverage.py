from typing import Any, Literal

from pydantic import Field

from gemma4_agent.task_curation.behavioral_contract import _check_ref
from gemma4_agent.task_curation.bound_schema import bind_line_ranges
from gemma4_agent.task_curation.contracts import StrictRecord, parse_object
from gemma4_agent.task_curation.evidence import EvidenceRef
from gemma4_agent.task_curation.failures import TechnicalFailure


class InvalidImplementation(StrictRecord):
    implementation: str = Field(min_length=1)
    violates_required_property: bool
    passes_all_current_tests: Literal["yes", "no", "uncertain"]
    test_evidence: EvidenceRef | None
    trace: str = Field(min_length=1)


class PropertyCoverage(StrictRecord):
    property: str = Field(min_length=1)
    status: Literal["covered", "gap", "uncertain"]
    issue_evidence: EvidenceRef
    test_evidence: list[EvidenceRef]
    invalid_implementation: InvalidImplementation


class RequirementCoverage(StrictRecord):
    requirement_index: int = Field(ge=0)
    classification: Literal["required", "not_requirement", "uncertain"]
    issue_evidence: EvidenceRef
    reason: str = Field(min_length=1)
    properties: list[PropertyCoverage]


class CoverageVerdict(StrictRecord):
    required_behaviors_covered: Literal["pass", "fail", "uncertain"]
    reason: str = Field(min_length=1)
    requirement_findings: list[RequirementCoverage]
    additional_gaps: list[str]
    unassessed_properties: list[str]


def coverage_schema(catalog: dict[str, dict[str, Any]], count: int) -> dict[str, Any]:
    schema = bind_line_ranges(CoverageVerdict.model_json_schema(), "test_coverage", catalog)
    schema["properties"]["requirement_findings"].update(minItems=count, maxItems=count)
    schema["$defs"]["RequirementCoverage"]["properties"]["requirement_index"].update(
        maximum=max(0, count - 1)
    )

    def strip_lengths(value: Any) -> None:
        if isinstance(value, dict):
            value.pop("minLength", None)
            for child in value.values():
                strip_lengths(child)
        elif isinstance(value, list):
            for child in value:
                strip_lengths(child)

    strip_lengths(schema)
    return schema


def audit_coverage(
    answer: str, catalog: dict[str, dict[str, Any]], requirement_count: int
) -> tuple[dict[str, Any], bool]:
    """Validate model evidence and apply a separate veto, without executing its examples."""
    review = CoverageVerdict.model_validate(parse_object(answer))
    indices = [finding.requirement_index for finding in review.requirement_findings]
    if requirement_count < 1 or sorted(indices) != list(range(requirement_count)):
        raise TechnicalFailure(
            "coverage_requirements_invalid", "Every issue-only requirement must be assessed once"
        )
    passed = (
        review.required_behaviors_covered == "pass"
        and not review.additional_gaps
        and not review.unassessed_properties
    )
    for finding in review.requirement_findings:
        _check_ref(finding.issue_evidence, catalog, {"issue"})
        if finding.classification == "not_requirement":
            if finding.properties:
                raise TechnicalFailure(
                    "coverage_classification_invalid", "Non-requirement must not claim coverage"
                )
            continue
        if finding.classification == "uncertain":
            passed = False
        if not finding.properties:
            raise TechnicalFailure(
                "coverage_properties_missing", "Required behavior lacks a property assessment"
            )
        for prop in finding.properties:
            _check_ref(prop.issue_evidence, catalog, {"issue"})
            for ref in prop.test_evidence:
                _check_ref(ref, catalog, {"test"})
            example = prop.invalid_implementation
            if example.test_evidence is not None:
                _check_ref(example.test_evidence, catalog, {"test"})
            if example.passes_all_current_tests == "no" and example.test_evidence is None:
                raise TechnicalFailure(
                    "coverage_failure_support_missing",
                    "Claimed test failure lacks current evidence",
                )
            if prop.status == "covered" and not prop.test_evidence:
                raise TechnicalFailure(
                    "coverage_support_missing", "Covered property lacks current test evidence"
                )
            passed = passed and (
                prop.status == "covered"
                and example.violates_required_property
                and example.passes_all_current_tests == "no"
            )
    return review.model_dump(), passed
