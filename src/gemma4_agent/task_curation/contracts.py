import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from gemma4_agent.task_curation.failures import TechnicalFailure


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Check(StrictRecord):
    status: Literal["pass", "fail", "uncertain"]
    reason: str = Field(min_length=1)
    issue_quote: str
    test_quote: str


class Verdict(StrictRecord):
    no_solution_disclosure: Check
    tests_match_issue: Check
    reference_patch_matches_issue: Check
    original_requirements_preserved: Check
    requested_behaviors: list[str] = Field(min_length=1)
    unsupported_test_requirements: list[str]


class TestEdit(StrictRecord):
    path: str
    old: str = Field(min_length=1)
    new: str
    reason: str = Field(min_length=1)


class Repair(StrictRecord):
    possible: bool
    issue_replacement: str | None
    test_edits: list[TestEdit]
    explanation: str = Field(min_length=1)


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value: Any) -> str:
    return sha_text(json.dumps(value, sort_keys=True, ensure_ascii=False))


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def parse_object(text: str) -> dict[str, Any]:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError("Nonfinite JSON: " + value)

    result = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    if not isinstance(result, dict):
        raise ValueError("Expected one complete JSON object")
    return result


def audit_verdict(
    verdict: Verdict, issue: str, test_patch: str, test_files: dict[str, str] | None = None
) -> bool:
    for name in [
        "no_solution_disclosure",
        "tests_match_issue",
        "reference_patch_matches_issue",
        "original_requirements_preserved",
    ]:
        check = getattr(verdict, name)
        if check.issue_quote and check.issue_quote not in issue:
            raise TechnicalFailure(
                "citation_mismatch",
                "Issue citation is not an exact candidate substring",
                check=name,
                field="issue_quote",
                allowed_sources=["candidate_issue"],
            )
        if check.test_quote and not any(
            check.test_quote in text for text in [test_patch, *(test_files or {}).values()]
        ):
            raise TechnicalFailure(
                "citation_mismatch",
                "Test citation is not an exact candidate substring",
                check=name,
                field="test_quote",
                allowed_sources=["candidate_test_patch", "current_post_patch_test_files"],
            )
        if (
            name == "tests_match_issue"
            and check.status == "pass"
            and (not check.issue_quote.strip() or not check.test_quote.strip())
        ):
            raise TechnicalFailure(
                "missing_alignment_evidence",
                "Passing alignment needs both issue and test evidence",
                check=name,
            )
    return not verdict.unsupported_test_requirements and all(
        getattr(verdict, name).status == "pass"
        for name in [
            "no_solution_disclosure",
            "tests_match_issue",
            "reference_patch_matches_issue",
            "original_requirements_preserved",
        ]
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [parse_object(line) for line in stream if line.strip()]
