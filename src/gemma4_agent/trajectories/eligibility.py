import json
import shlex
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from unidiff import PatchSet

from gemma4_agent.trajectories.alignment import AlignmentDecision, IssueRequirement
from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord, digest, write_json
from gemma4_agent.trajectories.provider import structured_call
from gemma4_agent.trajectories.sandbox import NativeSandbox


class RejectionEvidence(StrictRecord):
    source: Literal["original_issue", "production_patch"]
    quote: str = Field(min_length=3)
    explanation: str = Field(min_length=12)


class EligibilityVerdict(StrictRecord):
    decision: Literal["accept", "reject"]
    category: Literal["eligible", "solution_disclosed", "unsupported_patch"]
    reason: str = Field(min_length=12)
    requirements: list[IssueRequirement]
    rejection_evidence: list[RejectionEvidence]
    uncertainties: list[str]


class SourceLines(StrictRecord):
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)


class RequirementSelection(StrictRecord):
    identifier: str = Field(min_length=1)
    issue_lines: SourceLines
    meaning: str = Field(min_length=5)
    patch_paths: list[str]


class RejectionSelection(StrictRecord):
    source: Literal["original_issue", "production_patch"]
    source_lines: SourceLines
    explanation: str = Field(min_length=12)


class EligibilitySelection(StrictRecord):
    decision: Literal["accept", "reject"]
    category: Literal["eligible", "solution_disclosed", "unsupported_patch"]
    reason: str = Field(min_length=12)
    requirements: list[RequirementSelection]
    rejection_evidence: list[RejectionSelection]
    uncertainties: list[str]


def quote_lines(source: str, span: SourceLines) -> str:
    """Extract a contiguous literal span; models select indices instead of copying text."""
    lines = source.splitlines(keepends=True)
    if not 1 <= span.first_line <= span.last_line <= len(lines):
        raise ValueError(f"Source line range must lie within 1..{len(lines)}")
    quote = "".join(lines[span.first_line - 1 : span.last_line])
    if len(quote.strip()) < 3:
        raise ValueError("Selected evidence is empty or shorter than three characters")
    return quote


def parse_eligibility(
    text: str, issue: str, patch: str, citations: Literal["quotes", "line_ranges"] = "quotes"
) -> tuple[EligibilityVerdict, dict[str, Any] | None]:
    """Resolve model-selected evidence against the exact supplied source bytes."""
    if citations == "quotes":
        verdict = EligibilityVerdict.model_validate_json(text)
        selection = None
    else:
        selected = EligibilitySelection.model_validate_json(text)
        verdict = EligibilityVerdict(
            decision=selected.decision,
            category=selected.category,
            reason=selected.reason,
            requirements=[
                IssueRequirement(
                    identifier=row.identifier,
                    quote=quote_lines(issue, row.issue_lines),
                    meaning=row.meaning,
                    patch_paths=row.patch_paths,
                )
                for row in selected.requirements
            ],
            rejection_evidence=[
                RejectionEvidence(
                    source=row.source,
                    quote=quote_lines(
                        issue if row.source == "original_issue" else patch, row.source_lines
                    ),
                    explanation=row.explanation,
                )
                for row in selected.rejection_evidence
            ],
            uncertainties=selected.uncertainties,
        )
        selection = selected.model_dump()
    validate_eligibility(verdict, issue, patch)
    return verdict, selection


def validate_eligibility(verdict: EligibilityVerdict, issue: str, patch: str) -> None:
    """Missing reproducer machinery is never evidence that a task is unsuitable."""
    paths = {file.path for file in PatchSet(patch)}
    for requirement in verdict.requirements:
        if " ".join(requirement.quote.split()) not in " ".join(issue.split()):
            raise ValueError(
                f"Requirement {requirement.identifier!r} has a nonliteral quote: "
                f"{requirement.quote!r}. Copy one contiguous original issue span without "
                "ellipses or joining separated excerpts."
            )
        if verdict.decision == "accept" and (
            not requirement.patch_paths or not set(requirement.patch_paths) <= paths
        ):
            raise ValueError("Eligibility requirement refers to nonexistent production paths")
    identifiers = [row.identifier for row in verdict.requirements]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate eligibility requirement")
    if verdict.decision == "accept":
        if verdict.category != "eligible" or not verdict.requirements or verdict.rejection_evidence:
            raise ValueError("Accepted task requires issue-grounded objectives and no rejection")
        return
    if verdict.category == "eligible" or not verdict.rejection_evidence:
        raise ValueError(
            "Task rejection requires explicit solution-disclosure or mismatch evidence"
        )
    for row in verdict.rejection_evidence:
        source = issue if row.source == "original_issue" else patch
        if " ".join(row.quote.split()) not in " ".join(source.split()):
            raise ValueError(
                f"Rejection quote {row.quote!r} is absent from {row.source}. "
                "Copy an exact contiguous span without reformulating or joining excerpts."
            )
    sources = {row.source for row in verdict.rejection_evidence}
    if "original_issue" not in sources or (
        verdict.category == "unsupported_patch" and "production_patch" not in sources
    ):
        raise ValueError(
            "Mismatch needs both issue and patch evidence; disclosure needs issue text"
        )


def eligibility_request(
    issue: str,
    patch: str,
    sources: list[dict[str, Any]],
    policy: str,
    error: str = "",
    *,
    citations: Literal["quotes", "line_ranges"] = "quotes",
) -> list[dict[str, str]]:
    payload = {
        "original_issue": issue,
        "production_patch": patch,
        "actual_base_source": sources,
        "output_schema": (
            EligibilitySelection if citations == "line_ranges" else EligibilityVerdict
        ).model_json_schema(),
        "previous_schema_error": error,
        "scope": "Eligibility only. No executable check, native labels or test_patch are supplied.",
    }
    if citations == "line_ranges":
        payload["source_lines"] = {
            name: [
                {"line": number, "text": text}
                for number, text in enumerate(source.splitlines(keepends=True), 1)
            ]
            for name, source in [("original_issue", issue), ("production_patch", patch)]
        }
        policy += (
            "\nCitation mode: line_ranges. Return EligibilitySelection JSON from the supplied "
            "schema, not copied quotations. For requirements select issue_lines; for rejection "
            "evidence select source_lines. first_line and last_line are inclusive, one-based "
            "indices in source_lines for the claimed source. The executor extracts the literal "
            "text. Use one short contiguous range per objective/evidence. Do not invent line "
            "numbers, quote fields or merge separated spans. Eligibility criteria are unchanged."
        )
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def eligibility_alignment(verdict: EligibilityVerdict) -> AlignmentDecision:
    return AlignmentDecision(
        decision="accept",
        reason=verdict.reason,
        requirements=verdict.requirements,
        unrelated_changes=[],
        check_script="",
    )


async def judge_eligibility(
    config: CollectionConfig,
    sandbox: NativeSandbox,
    image: str,
    snapshot: Path,
    task: dict[str, Any],
    patch: str,
    directory: Path,
    policy: Path,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "production.diff").write_text(patch)
    paths = sorted({file.path for file in PatchSet(patch)})
    reader = (
        "import json; from pathlib import Path; paths=" + repr(paths) + "; "
        "print(json.dumps([dict(filepath=p,content=Path(p).read_text() if Path(p).is_file() "
        "else None) for p in paths]))"
    )
    container = sandbox.start(image, snapshot, task["base_commit"], str(directory) + ":source")
    try:
        observation = sandbox.exec(container, "python -c " + shlex.quote(reader), timeout=60)
        if observation.exit_code:
            raise ValueError("Eligibility base inspection did not execute")
        sources = json.loads(observation.stdout)
    finally:
        sandbox.stop(container)
    payload = {
        "original_issue": task["problem_statement"],
        "production_patch": patch,
        "actual_base_source": sources,
    }
    write_json(directory / "inputs.json", payload)
    error = ""
    record: dict[str, Any] = {
        "accepted": False,
        "selected_attempt": 0,
        "production_patch_sha256": digest(directory / "production.diff"),
    }
    for attempt in range(3):
        stage = directory / f"attempt-{attempt}"
        record["selected_attempt"] = attempt
        try:
            text, _ = await structured_call(
                config,
                stage / "proposal",
                eligibility_request(
                    task["problem_statement"],
                    patch,
                    sources,
                    policy.read_text(),
                    error,
                    citations=config.eligibility_citations,
                ),
            )
            verdict, selection = parse_eligibility(
                text, task["problem_statement"], patch, config.eligibility_citations
            )
            record["eligibility"] = verdict.model_dump()
            if selection is not None:
                record["citation_selection"] = selection
            if verdict.decision == "reject":
                # A second reviewer does not see the first verdict: confirm concrete exclusions only.
                text, _ = await structured_call(
                    config,
                    stage / "confirmation",
                    eligibility_request(
                        task["problem_statement"],
                        patch,
                        sources,
                        policy.read_text(),
                        citations=config.eligibility_citations,
                    ),
                )
                confirmation, selection = parse_eligibility(
                    text, task["problem_statement"], patch, config.eligibility_citations
                )
                record["confirmation"] = confirmation.model_dump()
                if selection is not None:
                    record["confirmation_citation_selection"] = selection
                if confirmation.decision == "reject" and confirmation.category == verdict.category:
                    record.update(reason=verdict.reason, exclusion_category=verdict.category)
                    write_json(directory / "result.json", record)
                    return record
                if confirmation.decision == "accept":
                    verdict = confirmation
                else:
                    error = (
                        "Reviewers disagree on exclusion category; reassess only concrete evidence."
                    )
                    continue
            record.update(
                accepted=True,
                decision=eligibility_alignment(verdict).model_dump(),
                reason=verdict.reason,
                public_probe_required=False,
            )
            write_json(directory / "result.json", record)
            return record
        except (ValueError, SyntaxError) as exc:
            error = type(exc).__name__ + ": " + str(exc)
            write_json(stage / "failure.json", {"error": error})
    record.update(reason=error, operational_judging_failure=True)
    write_json(directory / "result.json", record)
    return record


def audit_eligibility(
    directory: Path,
    issue: str,
    patch: str,
    judgment: dict[str, Any],
    policy: str,
    *,
    citations: Literal["quotes", "line_ranges"] = "quotes",
) -> None:
    from gemma4_agent.trajectories.audit import check_provider_lineage

    stage = directory / f"attempt-{judgment['selected_attempt']}"
    verdict, selection = parse_eligibility(
        (stage / "proposal/answer.txt").read_text(), issue, patch, citations
    )
    if selection is not None and selection != judgment["citation_selection"]:
        raise ValueError("Eligibility source indices differ from the actual provider answer")
    inputs = json.loads((directory / "inputs.json").read_text())
    request = json.loads((stage / "proposal/effective_request.json").read_text())
    payload = json.loads(request[1]["content"])
    if request != eligibility_request(
        issue,
        patch,
        inputs["actual_base_source"],
        policy,
        payload["previous_schema_error"],
        citations=citations,
    ):
        raise ValueError("Eligibility reviewer received changed policy or additional private data")
    if (
        payload["original_issue"] != issue
        or payload["production_patch"] != patch
        or payload["actual_base_source"] != inputs["actual_base_source"]
        or payload["output_schema"]
        != (
            EligibilitySelection if citations == "line_ranges" else EligibilityVerdict
        ).model_json_schema()
    ):
        raise ValueError("Eligibility reviewer received changed input")
    check_provider_lineage(
        stage / "proposal", json.loads((stage / "proposal/usage.json").read_text())
    )
    if verdict.model_dump() != judgment["eligibility"]:
        raise ValueError("Eligibility verdict differs from actual provider answer")
    if verdict.decision == "reject":
        confirmed_request = json.loads((stage / "confirmation/effective_request.json").read_text())
        if confirmed_request != eligibility_request(
            issue, patch, inputs["actual_base_source"], policy, citations=citations
        ):
            raise ValueError("Second eligibility review was contaminated by prior verdicts")
        confirmation, selection = parse_eligibility(
            (stage / "confirmation/answer.txt").read_text(), issue, patch, citations
        )
        if selection is not None and selection != judgment["confirmation_citation_selection"]:
            raise ValueError("Second reviewer source indices changed")
        check_provider_lineage(
            stage / "confirmation", json.loads((stage / "confirmation/usage.json").read_text())
        )
        if (
            confirmation.model_dump() != judgment["confirmation"]
            or confirmation.decision != "accept"
        ):
            raise ValueError("Disputed initial rejection has no actual accepted second verdict")
        verdict = confirmation
    if (
        not judgment["accepted"]
        or eligibility_alignment(verdict).model_dump() != judgment["decision"]
    ):
        raise ValueError("Eligibility decision or issue objectives changed")
