import json
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.task_curation.contracts import StrictRecord, Verdict, parse_object
from gemma4_agent.task_curation.failures import TechnicalFailure

CHECKS = (
    "no_solution_disclosure",
    "tests_match_issue",
    "reference_patch_matches_issue",
    "original_requirements_preserved",
)


class EvidenceRef(StrictRecord):
    source: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class ReferencedCheck(StrictRecord):
    status: Literal["pass", "fail", "uncertain"]
    reason: str = Field(min_length=1, max_length=1600)
    issue_evidence: EvidenceRef | None
    test_evidence: EvidenceRef | None


class ReferencedVerdict(StrictRecord):
    no_solution_disclosure: ReferencedCheck
    tests_match_issue: ReferencedCheck
    reference_patch_matches_issue: ReferencedCheck
    original_requirements_preserved: ReferencedCheck
    requested_behaviors: list[str] = Field(min_length=1)
    unsupported_test_requirements: list[str]


class DisclosureVerdict(StrictRecord):
    status: Literal["pass", "fail", "uncertain"]
    reason: str = Field(min_length=1, max_length=1600)
    issue_evidence: EvidenceRef


class AlignmentVerdict(StrictRecord):
    tests_match_issue: ReferencedCheck
    reference_patch_matches_issue: ReferencedCheck
    original_requirements_preserved: ReferencedCheck
    requested_behaviors: list[str] = Field(min_length=1)
    unsupported_test_requirements: list[str]


def resolve_scoped_verdict(
    disclosure_answer: str, alignment_answer: str, catalog: dict[str, dict[str, Any]]
) -> Verdict:
    """Combine disjoint checks without changing either provider's status or reason."""
    disclosure = DisclosureVerdict.model_validate(parse_object(disclosure_answer))
    alignment = AlignmentVerdict.model_validate(parse_object(alignment_answer))
    combined = alignment.model_dump() | {
        "no_solution_disclosure": disclosure.model_dump() | {"test_evidence": None}
    }
    return resolve_verdict(json.dumps(combined, ensure_ascii=False), catalog)


def evidence_catalog(
    candidate: dict[str, Any], test_files: dict[str, str] | None
) -> dict[str, dict[str, Any]]:
    sources = {
        "issue": ("issue", None, candidate["problem_statement"]),
        "test_patch": ("test", None, candidate["test_patch"]),
    }
    for index, (path, text) in enumerate(sorted((test_files or {}).items())):
        sources[f"test_file_{index}"] = ("test", path, text)
    return {
        key: {"kind": kind, "path": path, "lines": text.splitlines(keepends=True)}
        for key, (kind, path, text) in sources.items()
    }


def resolve_verdict(answer: str, catalog: dict[str, dict[str, Any]]) -> Verdict:
    """Resolve source coordinates without fuzzy matching or model-text repair."""
    referenced = ReferencedVerdict.model_validate(parse_object(answer))
    result = referenced.model_dump()
    for name in CHECKS:
        check = getattr(referenced, name)
        resolved = {"status": check.status, "reason": check.reason}
        for kind in ("issue", "test"):
            ref = getattr(check, kind + "_evidence")
            quote = ""
            if ref is not None:
                source = catalog.get(ref.source)
                if (
                    source is None
                    or source["kind"] != kind
                    or not 1 <= ref.start_line <= ref.end_line <= len(source["lines"])
                ):
                    raise TechnicalFailure(
                        "evidence_reference_invalid",
                        "Evidence must select existing lines of the correct source",
                        check=name,
                        field=kind + "_evidence",
                        reference=ref.model_dump(),
                    )
                quote = "".join(source["lines"][ref.start_line - 1 : ref.end_line])
            resolved[kind + "_quote"] = quote
        result[name] = resolved
    return Verdict.model_validate(result)
