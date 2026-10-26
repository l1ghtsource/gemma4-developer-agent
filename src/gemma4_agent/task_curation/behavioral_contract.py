import json
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.task_curation.contracts import StrictRecord, Verdict, parse_object
from gemma4_agent.task_curation.evidence import (
    DisclosureVerdict,
    EvidenceRef,
    ReferencedCheck,
    evidence_catalog,
    resolve_verdict,
)
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.issue_contract import (
    IssueContract,
    IssueRequirement,
    audit_issue_contract,
)


class BlockingGap(StrictRecord):
    missing: str = Field(min_length=1)
    why_required: str = Field(min_length=1)
    issue_evidence: EvidenceRef


class BehavioralContract(StrictRecord):
    status: Literal["sufficient", "insufficient"]
    reason: str = Field(min_length=1)
    requirements: list[IssueRequirement]
    implementation_hints: list[IssueRequirement]
    blocking_gaps: list[BlockingGap]
    nonblocking_notes: list[str]


def audit_behavioral_contract(contract: BehavioralContract, issue: str) -> bool:
    requirements = [
        *contract.requirements,
        *[
            IssueRequirement(behavior=gap.why_required, evidence=gap.issue_evidence)
            for gap in contract.blocking_gaps
        ],
    ]
    supported = audit_issue_contract(
        IssueContract(
            status=contract.status,
            reason=contract.reason,
            requirements=requirements,
            implementation_hints=contract.implementation_hints,
            missing_context=[gap.missing for gap in contract.blocking_gaps],
        ),
        issue,
    )
    return supported and bool(contract.requirements)


class TestRequirement(StrictRecord):
    requirement: str = Field(min_length=1)
    test_evidence: EvidenceRef
    basis: Literal["issue", "base_contract", "logical_implication", "unsupported", "uncertain"]
    support_evidence: EvidenceRef | None
    reason: str = Field(min_length=1)
    alternative_correct_implementation: str | None


class TestAlignmentVerdict(StrictRecord):
    tests_match_issue: ReferencedCheck
    requested_behaviors: list[str] = Field(min_length=1)
    unsupported_test_requirements: list[str]
    requirement_findings: list[TestRequirement] = Field(min_length=1)


class ReferenceVerdict(StrictRecord):
    reference_patch_matches_issue: ReferencedCheck
    original_requirements_preserved: ReferencedCheck


class AlternativeAnalysis(StrictRecord):
    candidate_implementation: str = Field(min_length=1)
    preserves_required_behavior: bool
    preserves_existing_public_contract: bool
    fails_this_requirement: bool
    explanation: str = Field(min_length=1)


class AnalyzedTestRequirement(TestRequirement):
    alternative_analysis: AlternativeAnalysis


class AnalyzedTestAlignmentVerdict(TestAlignmentVerdict):
    requirement_findings: list[AnalyzedTestRequirement] = Field(min_length=1)


def behavioral_catalog(
    candidate: dict[str, Any],
    test_files: dict[str, str],
    base_production_files: dict[str, str],
    base_test_files: dict[str, str],
) -> dict[str, dict[str, Any]]:
    catalog = evidence_catalog(candidate, test_files)
    del catalog["test_patch"]
    for prefix, files in [
        ("base_production", base_production_files),
        ("base_test", base_test_files),
    ]:
        for index, (path, text) in enumerate(sorted(files.items())):
            catalog[f"{prefix}_{index}"] = {
                "kind": "base",
                "path": path,
                "lines": text.splitlines(keepends=True),
            }
    return catalog


def numbered(catalog: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        key: {**source, "lines": list(enumerate(source["lines"], 1))}
        for key, source in catalog.items()
    }


def behavioral_payload(
    kind: str,
    original: dict[str, Any],
    candidate: dict[str, Any],
    *,
    test_files: dict[str, str] | None,
    production_files: dict[str, str] | None,
    base_production_files: dict[str, str] | None,
    base_test_files: dict[str, str] | None,
    issue_contract: dict[str, Any] | None,
    verdict: dict[str, Any] | None,
) -> dict[str, Any]:
    if any(
        value is None
        for value in [
            test_files,
            production_files,
            base_production_files,
            base_test_files,
            issue_contract,
        ]
    ):
        raise TechnicalFailure(
            "behavioral_context_missing", "Complete frozen source context required"
        )
    catalog = behavioral_catalog(
        candidate, test_files or {}, base_production_files or {}, base_test_files or {}
    )
    if not any(source["kind"] == "test" for source in catalog.values()):
        raise TechnicalFailure("behavioral_context_missing", "No current test files supplied")
    common = {"repository": original["repo"], "base_commit": original["base_commit"]}
    if kind == "test_alignment":
        return common | {
            "candidate_evidence": numbered(catalog),
            "issue_only_observable_requirements": [
                item["behavior"] for item in (issue_contract or {})["requirements"]
            ],
            "context_scope": "Current issue and whole current test files; base files only for paths touched by the immutable production/test patches. No reference patch, post-patch production source, original recipe, previous verdict or repair rationale. Base tests are evidence of existing behavior, not proof every assertion is necessary.",
        }
    payload = common | {
        "original_issue": original["problem_statement"],
        "candidate_evidence": numbered({"issue": catalog["issue"]}),
        "original_issue_contract_before_patch_and_test_exposure": issue_contract,
        "production_patch": original["patch"],
        "original_reference_post_patch_files": production_files,
    }
    if kind == "repair":
        payload["candidate_evidence"] = numbered(catalog)
        payload["judge_verdict"] = verdict
    elif kind != "judge":
        raise ValueError("Unsupported behavioral request kind")
    return payload


def _check_ref(ref: EvidenceRef, catalog: dict[str, dict[str, Any]], kinds: set[str]) -> None:
    source = catalog.get(ref.source)
    if (
        source is None
        or source["kind"] not in kinds
        or not 1 <= ref.start_line <= ref.end_line <= len(source["lines"])
        or not "".join(source["lines"][ref.start_line - 1 : ref.end_line]).strip()
    ):
        raise TechnicalFailure("requirement_evidence_invalid", "Invalid test requirement evidence")


def resolve_behavioral_verdict(
    disclosure_answer: str,
    test_answer: str,
    reference_answer: str,
    catalog: dict[str, dict[str, Any]],
    *,
    require_alternatives: bool = False,
) -> tuple[Verdict, list[dict[str, Any]]]:
    disclosure = DisclosureVerdict.model_validate(parse_object(disclosure_answer))
    test_schema = AnalyzedTestAlignmentVerdict if require_alternatives else TestAlignmentVerdict
    tests = test_schema.model_validate(parse_object(test_answer))
    reference = ReferenceVerdict.model_validate(parse_object(reference_answer))
    unsupported = list(tests.unsupported_test_requirements)
    for finding in tests.requirement_findings:
        if isinstance(finding, AnalyzedTestRequirement):
            alternative = finding.alternative_analysis
            if (
                alternative.preserves_required_behavior
                and alternative.preserves_existing_public_contract
                and alternative.fails_this_requirement
            ):
                unsupported.append(
                    finding.requirement + ": " + alternative.candidate_implementation
                )
        _check_ref(finding.test_evidence, catalog, {"test"})
        if finding.support_evidence is not None:
            kinds = {"base"} if finding.basis == "base_contract" else {"issue", "base"}
            if finding.basis == "issue":
                kinds = {"issue"}
            _check_ref(finding.support_evidence, catalog, kinds)
        if (
            finding.basis in {"issue", "base_contract", "logical_implication"}
            and finding.support_evidence is None
        ):
            raise TechnicalFailure(
                "requirement_support_missing", "Supported requirement lacks source evidence"
            )
        if (
            finding.basis in {"unsupported", "uncertain"}
            or (finding.alternative_correct_implementation or "").strip()
        ):
            unsupported.append(finding.requirement + ": " + finding.reason)
    for check in [
        reference.reference_patch_matches_issue,
        reference.original_requirements_preserved,
    ]:
        if check.test_evidence is not None:
            raise TechnicalFailure(
                "reference_scope_invalid", "Reference reviewer did not receive tests"
            )
    combined = reference.model_dump() | {
        "no_solution_disclosure": disclosure.model_dump() | {"test_evidence": None},
        "tests_match_issue": tests.tests_match_issue.model_dump(),
        "requested_behaviors": tests.requested_behaviors,
        "unsupported_test_requirements": unsupported,
    }
    return resolve_verdict(json.dumps(combined, ensure_ascii=False), catalog), [
        item.model_dump() for item in tests.requirement_findings
    ]
