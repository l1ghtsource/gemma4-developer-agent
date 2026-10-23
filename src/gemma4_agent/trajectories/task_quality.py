import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord, write_json
from gemma4_agent.trajectories.provider import structured_call

Source = Literal["original_issue", "production_diff", "withheld_test_diff"]
Question = Literal["no_solution_disclosure", "patch_alignment", "test_alignment", "task_sufficient"]
QUESTIONS: tuple[Question, ...] = (
    "no_solution_disclosure",
    "patch_alignment",
    "test_alignment",
    "task_sufficient",
)
REQUIRED_SOURCES: dict[Question, set[Source]] = {
    "no_solution_disclosure": {"original_issue"},
    "patch_alignment": {"original_issue", "production_diff"},
    "test_alignment": {"original_issue", "withheld_test_diff"},
    "task_sufficient": {"original_issue"},
}


class TaskQualityCase(StrictRecord):
    task_id: str = Field(min_length=1)
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    base_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    original_issue: str = Field(min_length=1)
    production_diff: str = Field(min_length=1)
    withheld_test_diff: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonblank_sources(self) -> "TaskQualityCase":
        if any(not value.strip() for value in self.sources().values()):
            raise ValueError("Task review requires all three complete nonblank sources")
        return self

    def sources(self) -> dict[Source, str]:
        return {
            "original_issue": self.original_issue,
            "production_diff": self.production_diff,
            "withheld_test_diff": self.withheld_test_diff,
        }


class TaskQualityQuote(StrictRecord):
    source: Source
    quote: str = Field(min_length=1, max_length=1600)


class TaskQualityAssessment(StrictRecord):
    question: Question
    status: Literal["pass", "refuse", "uncertain"]
    explanation: str = Field(min_length=1, max_length=2000)
    evidence: list[TaskQualityQuote] = Field(min_length=1, max_length=8)


class TaskQualityVerdict(StrictRecord):
    assessments: Annotated[list[TaskQualityAssessment], Field(min_length=4, max_length=4)]

    @model_validator(mode="after")
    def complete_questions(self) -> "TaskQualityVerdict":
        if tuple(row.question for row in self.assessments) != QUESTIONS:
            raise ValueError("Task review must answer all four original questions in order")
        return self


def task_quality_request(case: TaskQualityCase, policy: str) -> list[dict[str, str]]:
    """Give the private judge complete sources, never an expected label or solved trajectory."""
    if not policy.strip():
        raise ValueError("Task judge policy is missing")
    schema = TaskQualityVerdict.model_json_schema()
    # The installed grammar's length-bounded strings exclude JSON escapes.
    # Keep these limits in the strict decoded validator, including empty strings.
    for definition, field in [
        ("TaskQualityAssessment", "explanation"),
        ("TaskQualityQuote", "quote"),
    ]:
        wire_string = schema["$defs"][definition]["properties"][field]
        del wire_string["minLength"], wire_string["maxLength"]
    assessment_schema = schema["$defs"]["TaskQualityAssessment"]
    positions = []
    for question in QUESTIONS:
        position = deepcopy(assessment_schema)
        position["properties"]["question"] = {"type": "string", "const": question}
        positions.append(position)
    schema["properties"]["assessments"].update(prefixItems=positions, items=False)
    payload = {
        "repository": case.repo,
        "base_commit": case.base_commit,
        "sources": case.sources(),
        "questions_in_required_order": QUESTIONS,
        "quotation_rule": "Quote an exact nonblank substring of the named original source",
        "decoded_string_limits": {"explanation": [1, 2000], "quote": [1, 1600]},
        "output_schema": schema,
    }
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_task_quality_verdict(text: str) -> TaskQualityVerdict:
    """Decode the entire original answer without repairing duplicate keys or nonfinite values."""

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate task verdict key: " + key)
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError("Nonfinite task verdict value: " + value)

    value = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    return TaskQualityVerdict.model_validate(value)


def audit_task_quality_verdict(
    case: TaskQualityCase, verdict: TaskQualityVerdict
) -> dict[str, Any]:
    """Bind citations and conservative routing; consistency is not independent semantic truth."""
    sources = case.sources()
    matched_evidence = []
    for assessment in verdict.assessments:
        for quote in assessment.evidence:
            source = sources[quote.source]
            if not quote.quote.strip() or quote.quote not in source:
                raise ValueError("Task evidence quote differs from original source")
            start = source.index(quote.quote)
            matched_evidence.append(
                {
                    "question": assessment.question,
                    "source": quote.source,
                    "first_start": start,
                    "first_end": start + len(quote.quote),
                    "occurrences": source.count(quote.quote),
                }
            )
        cited = {quote.source for quote in assessment.evidence}
        if assessment.status == "pass" and not REQUIRED_SOURCES[assessment.question] <= cited:
            raise ValueError("Passing task assessment lacks its required source roles")
    source_hashes = {
        name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()
    }
    return {
        "schema": "private_task_semantics_review_v1",
        "task_id": case.task_id,
        "repo": case.repo,
        "base_commit": case.base_commit,
        "source_hashes": source_hashes,
        "case_sha256": hashlib.sha256(case.model_dump_json().encode()).hexdigest(),
        "task_semantics_passed": all(row.status == "pass" for row in verdict.assessments),
        "assessments": verdict.model_dump()["assessments"],
        "matched_evidence": matched_evidence,
        "citation_consistency_passed": True,
        "independent_semantic_truth_proven": False,
        "native_correctness_proven_by_judge": False,
        "benchmark_isolation_proven_by_judge": False,
        "training_qualified": False,
    }


async def review_task_quality(
    config: CollectionConfig, case: TaskQualityCase, policy: str, output: Path
) -> dict[str, Any]:
    """Enter one private, fully costed judge call; never rewrite or retry a failed answer."""
    if config.teacher_protocol not in {"deepseek_api", "deepseek_relay", "deepseek_vllm"}:
        raise ValueError("Fresh task review requires the explicit DeepSeek profile")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "case.json", case.model_dump())
    messages = task_quality_request(case, policy)
    write_json(output / "original-request.json", messages)
    text, usage = await structured_call(config, output / "judge", messages)
    with gzip.open(output / "judge/provider.jsonl.gz", "rt") as stream:
        calls = [json.loads(line) for line in stream]
    if len(calls) != 1 or calls[0]["response"]["choices"][0]["finish_reason"] != "stop":
        raise ValueError("Task judge needs one original completed response without truncation")
    call = calls[0]
    if (
        call["request"]["messages"] != messages
        or call["response"]["choices"][0]["message"].get("content") != text
    ):
        raise ValueError("Task judge answer or context differs from its original provider record")
    if not usage["usage_complete"]:
        raise ValueError("Task judge usage is incomplete")
    verdict = parse_task_quality_verdict(text)
    result = audit_task_quality_verdict(case, verdict)
    result.update(
        usage=usage,
        original_answer_sha256=hashlib.sha256(text.encode()).hexdigest(),
        original_request_sha256=hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
    )
    write_json(output / "result.json", result)
    return result
