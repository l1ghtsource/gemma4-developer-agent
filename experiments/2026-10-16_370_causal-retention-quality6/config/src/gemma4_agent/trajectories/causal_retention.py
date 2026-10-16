import hashlib
from copy import deepcopy
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from gemma4_agent.trajectories.contracts import StrictRecord, json_digest


class ThoughtVerdict(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    decision: Literal["keep", "omit"]
    reason: Literal["grounded_or_nonfactual", "private_guidance", "unestablished_fact"]
    original_line_index: int | None = Field(ge=0)

    @model_validator(mode="after")
    def require_disposition(self) -> Self:
        if self.decision == "keep":
            if self.reason != "grounded_or_nonfactual" or self.original_line_index is not None:
                raise ValueError("Kept thinking cannot select an omission line")
        elif self.reason == "grounded_or_nonfactual" or self.original_line_index is None:
            raise ValueError("Omitted thinking requires an original line and reason")
        return self


class BoundThoughtVerdict(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    message_index: int = Field(ge=2)
    original_utf8_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    original_quote: str
    verdict: ThoughtVerdict


class CausalRetentionPlan(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["causal_whole_thought_retention_v1"]
    source_messages_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decisions: list[BoundThoughtVerdict] = Field(max_length=60)


def thought_fields(messages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Enumerate complete original nonempty thinking fields without inventing missing text."""
    fields = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant" or "reasoning_content" not in message:
            continue
        value = message["reasoning_content"]
        if not isinstance(value, str):
            raise ValueError("Original thinking field must be text")
        if value.strip():
            fields.append((index, value))
    if len(fields) > 60:
        raise ValueError("Causal retention exceeds sixty original thinking fields")
    return fields


def thought_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def apply_causal_retention(
    original: list[dict[str, Any]],
    plan: CausalRetentionPlan,
    *,
    before_message: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply complete ordered decisions to whole fields; data binding proves no semantic truth."""
    plan = CausalRetentionPlan.model_validate(plan.model_dump())
    if json_digest(original) != plan.source_messages_sha256:
        raise ValueError("Causal retention source messages changed")
    end = len(original) if before_message is None else before_message
    if type(end) is not int or not 2 <= end <= len(original):
        raise ValueError("Causal retention prefix boundary is unavailable")
    expected = [(index, text) for index, text in thought_fields(original) if index < end]
    if [choice.message_index for choice in plan.decisions] != [index for index, _ in expected]:
        raise ValueError("Causal retention requires every original field in its original order")
    projected = deepcopy(original[:end])
    omitted = []
    for choice, (index, text) in zip(plan.decisions, expected, strict=True):
        if thought_digest(text) != choice.original_utf8_sha256:
            raise ValueError("Causal retention original thinking bytes changed")
        if choice.verdict.decision == "omit":
            line = choice.verdict.original_line_index
            lines = text.splitlines(keepends=True)
            if (
                line is None
                or line >= len(lines)
                or not lines[line].strip()
                or choice.original_quote != lines[line]
            ):
                raise ValueError(
                    "Causal retention omission quote is not the selected original line"
                )
            del projected[index]["reasoning_content"]
            omitted.append(choice.model_dump())
        elif choice.original_quote:
            raise ValueError("Causal retention kept field has an omission quote")
    return projected, {
        "schema": "causal_whole_thought_projection_v1",
        "source_messages_sha256": json_digest(original),
        "prefix_end_exclusive": end,
        "projected_messages_sha256": json_digest(projected),
        "omitted_original_fields": omitted,
        "text_rewritten": False,
        "actions_observations_assistant_content_and_final_unchanged": True,
        "data_consistency_not_semantic_truth_or_origin_authentication": True,
        "fresh_replay_substantive_reasoning_and_all_quality_gates_required": True,
        "training_qualified": False,
    }


def thought_verdict_schema(text: str) -> dict[str, Any]:
    """Expose both decisions; a grounded or invented claim can still be misclassified."""
    if not text.strip():
        raise ValueError("Causal retention schema requires original substantive text")
    common = {
        "type": "object",
        "required": ["decision", "reason", "original_line_index"],
        "additionalProperties": False,
    }
    return {
        "anyOf": [
            {
                **common,
                "properties": {
                    "decision": {"type": "string", "const": "keep"},
                    "reason": {"type": "string", "const": "grounded_or_nonfactual"},
                    "original_line_index": {"type": "null"},
                },
            },
            {
                **common,
                "properties": {
                    "decision": {"type": "string", "const": "omit"},
                    "reason": {
                        "type": "string",
                        "enum": ["private_guidance", "unestablished_fact"],
                    },
                    "original_line_index": {
                        "type": "integer",
                        "enum": [
                            i
                            for i, line in enumerate(text.splitlines(keepends=True))
                            if line.strip()
                        ],
                    },
                },
            },
        ]
    }
