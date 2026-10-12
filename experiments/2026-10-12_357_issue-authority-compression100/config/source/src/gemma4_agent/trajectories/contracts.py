import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StudentLimits(StrictRecord):
    context_tokens: int = Field(default=32768, ge=1024)
    sequence_tokens: int = Field(default=32768, ge=1024)
    generated_tokens: int = Field(default=8192, ge=1)
    tool_calls: int = Field(default=28, ge=1)
    turns: int = Field(default=60, ge=1)
    virtual_l4_seconds: float = Field(default=360, gt=0)
    command_seconds: int = Field(default=60, ge=1)


class CollectionConfig(StrictRecord):
    version: Literal[
        "teacher_factory_v1",
        "teacher_factory_v2",
        "teacher_factory_v3",
        "teacher_factory_v4",
        "teacher_factory_v5",
        "teacher_factory_v6",
    ] = "teacher_factory_v2"
    mode: Literal["blind", "reference_guided", "reference_rollout"] = "blind"
    rationale_mode: Literal["selection", "prefix_only", "actions_only"] = "selection"
    eligibility_citations: Literal["quotes", "line_ranges"] = "quotes"
    navigation_policy: Literal["search_first", "source_grounded"] = "search_first"
    structured_output: Literal["json_object", "json_schema"] = "json_object"
    compression_preflight: bool = False
    compression_command_preflight: bool = False
    compression_command_errors: bool = False
    compression_selection: Literal["retained", "omissions"] = "retained"
    compression_retention: Literal["all_distinct", "causal"] = "all_distinct"
    frozen_teacher_reuse: bool = False
    review_requirement_evidence: bool = False
    review_quote_typography_normalization: bool = False
    review_quote_layout_normalization: bool = False
    review_observation_line_index: bool = False
    review_quote_encoding: Literal["excerpt", "schema_enum"] = "excerpt"
    review_binding_attempts: int = Field(default=1, ge=1, le=3)
    review_issue_authority: bool = False
    guarded_file_tools: bool = False
    guarded_source_edits: bool = False
    teacher_student_budget_guidance: bool = False
    planner_output_tokens: int = Field(default=32768, ge=1024)
    planner_reasoning_effort: Literal["low", "high", "max"] = "low"
    seed: str = "glm-w4-training-100-v1"
    tasks: int = Field(default=100, ge=1)
    workers: int = Field(default=8, ge=1, le=16)
    teacher_attempts: int = Field(default=3, ge=1, le=10)
    compression_attempts: int = Field(default=4, ge=1, le=12)
    teacher_seconds: int = Field(default=3600, ge=1)
    teacher_turns: int = Field(default=300, ge=1)
    teacher_tool_calls: int = Field(default=400, ge=1)
    teacher_output_tokens: int = Field(default=16384, ge=1)
    teacher_context_tokens: int = Field(default=131072, ge=1024)
    teacher_tokenizer: str | None = None
    teacher_command_seconds: int = Field(default=180, ge=1)
    teacher_compaction: bool = True
    compaction_threshold: int = Field(default=64000, ge=1024)
    compaction_output_tokens: int = Field(default=8192, ge=1024)
    compaction_retention: int = Field(default=8, ge=1)
    model: str = "glm-5-3-flash"
    endpoint: str = "http://127.0.0.1:9590/v1"
    docker_host: str
    gemma_tokenizer: str
    student: StudentLimits = Field(default_factory=StudentLimits)


class CompactAction(StrictRecord):
    analysis: str = Field(default="", max_length=1000)
    tool_name: str
    arguments: dict[str, Any]


class CompactPlan(StrictRecord):
    steps: list[CompactAction] = Field(min_length=1, max_length=60)
    final: str = Field(default="", max_length=2000)


class ObservedActions(StrictRecord):
    steps: list[CompactAction] = Field(min_length=1, max_length=400)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def append_json(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
