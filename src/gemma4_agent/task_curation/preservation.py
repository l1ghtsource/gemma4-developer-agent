import json
from copy import deepcopy
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.task_curation.behavioral_contract import resolve_behavioral_verdict
from gemma4_agent.task_curation.bound_schema import bind_line_ranges
from gemma4_agent.task_curation.contracts import StrictRecord, Verdict, parse_object
from gemma4_agent.task_curation.evidence import EvidenceRef, ReferencedCheck
from gemma4_agent.task_curation.failures import TechnicalFailure


class PreservationFinding(StrictRecord):
    disposition: Literal["preserved", "missing", "changed", "uncertain", "not_requirement"]
    original_evidence: EvidenceRef
    candidate_evidence: EvidenceRef | None
    reason: str = Field(min_length=1)


class IndexedPreservationFinding(PreservationFinding):
    requirement_index: int = Field(ge=0)


class PreservationVerdict(StrictRecord):
    original_requirements_preserved: ReferencedCheck
    requirement_findings: list[IndexedPreservationFinding]
    additional_findings: list[PreservationFinding]
    unassessed_original_requirements: list[str]


class ReferenceOnlyVerdict(StrictRecord):
    reference_patch_matches_issue: ReferencedCheck


def preservation_payload(
    original: dict[str, Any], candidate: dict[str, Any], contract: dict[str, Any] | None
) -> dict[str, Any]:
    if not contract or not contract.get("requirements"):
        raise TechnicalFailure("preservation_context_missing", "Issue-only requirements required")
    return {
        "candidate_evidence": {
            "original_issue": {
                "kind": "original",
                "lines": list(
                    enumerate(original["problem_statement"].splitlines(keepends=True), 1)
                ),
            },
            "issue": {
                "kind": "issue",
                "lines": list(
                    enumerate(candidate["problem_statement"].splitlines(keepends=True), 1)
                ),
            },
        },
        "original_issue_only_interpretation": contract,
        "context_scope": "Only original and current issue text and the earlier issue-only interpretation. No production patch, test source, prior verdict or repair explanation. The interpretation is fallible; original issue text is authoritative.",
    }


def preservation_schema(
    catalog: dict[str, dict[str, Any]], requirement_count: int
) -> dict[str, Any]:
    schema = bind_line_ranges(PreservationVerdict.model_json_schema(), "judge", catalog)

    def ref(source: str) -> dict[str, Any]:
        result = deepcopy(schema["$defs"]["EvidenceRef"])
        result["properties"]["source"]["enum"] = [source]
        for key in ("start_line", "end_line"):
            result["properties"][key].update(
                minimum=1, maximum=max(1, len(catalog.get(source, {}).get("lines", [])))
            )
        return result

    for name in ("PreservationFinding", "IndexedPreservationFinding"):
        fields = schema["$defs"][name]["properties"]
        fields["original_evidence"] = ref("original_issue")
        fields["candidate_evidence"] = {"anyOf": [ref("issue"), {"type": "null"}]}
    schema["$defs"]["IndexedPreservationFinding"]["properties"]["requirement_index"].update(
        maximum=max(0, requirement_count - 1)
    )
    return schema


def _audit_span(ref: EvidenceRef, source: str, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if (
        ref.source != source
        or not 1 <= ref.start_line <= ref.end_line <= len(lines)
        or not "".join(lines[ref.start_line - 1 : ref.end_line]).strip()
    ):
        raise TechnicalFailure("preservation_evidence_invalid", "Invalid issue preservation span")


def audit_preservation(
    answer: str, original_issue: str, candidate_issue: str, contract: dict[str, Any]
) -> tuple[PreservationVerdict, bool]:
    review = PreservationVerdict.model_validate(parse_object(answer))
    requirements = contract["requirements"]
    indices = [item.requirement_index for item in review.requirement_findings]
    if sorted(indices) != list(range(len(requirements))):
        raise TechnicalFailure(
            "preservation_coverage_invalid", "Every extracted requirement must be assessed once"
        )
    for finding in review.requirement_findings:
        expected = requirements[finding.requirement_index]["evidence"]
        if finding.original_evidence.model_dump() != expected | {"source": "original_issue"}:
            raise TechnicalFailure(
                "preservation_requirement_mismatch", "Original requirement coordinates changed"
            )
    for finding in [*review.requirement_findings, *review.additional_findings]:
        _audit_span(finding.original_evidence, "original_issue", original_issue)
        if finding.candidate_evidence is not None:
            _audit_span(finding.candidate_evidence, "issue", candidate_issue)
        if finding.disposition == "preserved" and finding.candidate_evidence is None:
            raise TechnicalFailure(
                "preservation_support_missing", "Preserved requirement lacks current issue support"
            )
    check = review.original_requirements_preserved
    if check.test_evidence is not None:
        raise TechnicalFailure("preservation_scope_invalid", "Preservation reviewer has no tests")
    if check.issue_evidence is not None:
        _audit_span(check.issue_evidence, "issue", candidate_issue)
    passed = (
        check.status == "pass"
        and not review.unassessed_original_requirements
        and all(
            finding.disposition in {"preserved", "not_requirement"}
            for finding in [*review.requirement_findings, *review.additional_findings]
        )
    )
    return review, passed


def resolve_preserved_verdict(
    disclosure_answer: str,
    test_answer: str,
    reference_answer: str,
    preservation_answer: str,
    catalog: dict[str, dict[str, Any]],
    original_issue: str,
    candidate_issue: str,
    contract: dict[str, Any],
) -> tuple[Verdict, list[dict[str, Any]], dict[str, Any], bool]:
    reference = ReferenceOnlyVerdict.model_validate(parse_object(reference_answer))
    preservation, passed = audit_preservation(
        preservation_answer, original_issue, candidate_issue, contract
    )
    combined_reference = reference.model_dump() | {
        "original_requirements_preserved": preservation.original_requirements_preserved.model_dump()
    }
    verdict, findings = resolve_behavioral_verdict(
        disclosure_answer,
        test_answer,
        json.dumps(combined_reference, ensure_ascii=False),
        catalog,
        require_alternatives=True,
    )
    return verdict, findings, preservation.model_dump(), passed
