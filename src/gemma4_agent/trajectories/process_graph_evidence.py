from copy import deepcopy
from typing import Any

from pydantic import ConfigDict, Field

from gemma4_agent.trajectories.contracts import StrictRecord
from gemma4_agent.trajectories.factual import (
    PublicFactQuote,
    fact_evidence_sources,
    indexed_public_evidence,
    selected_fact_quote,
)


class IndexedGraphEvidence(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True)

    source_id: str = Field(pattern=r"^m[0-9]+-s[0-9]+$")
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)


def graph_assessment_context(messages: list[dict[str, Any]], start: int) -> dict[str, Any]:
    """Index unchanged observations; never turn actor proposals into evidence."""
    if type(start) is not int or not 2 <= start < len(messages):
        raise ValueError("Graph assessment needs an actual new assistant boundary")
    indices = [i for i in range(start, len(messages)) if messages[i]["role"] == "assistant"]
    if not 1 <= len(indices) <= 5:
        raise ValueError("Graph assessment requires one through five actual assistant rows")
    sources = [
        row
        for row in indexed_public_evidence(messages)
        if row["role"] in {"user", "tool"} and row["source_kind"] == "observation"
    ]
    return {
        "indexed_public_evidence": sources,
        "public_message_index": [
            {"message_index": index, "role": message["role"]}
            for index, message in enumerate(messages)
        ],
        "grounding_scopes": {
            f"m{index}": {
                "assistant_index": index,
                "original_assistant_message": deepcopy(messages[index]),
                "earlier_source_ids": [
                    row["source_id"] for row in sources if row["message_index"] < index
                ],
            }
            for index in indices
        },
    }


def _source_schema(sources: list[dict[str, Any]]) -> dict[str, Any]:
    variants = []
    for source in sources:
        limit = len(source["lines"])
        if not limit:
            continue
        variants.append(
            {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string", "const": source["source_id"]},
                    "first_line": {"type": "integer", "minimum": 1, "maximum": limit},
                    "last_line": {"type": "integer", "minimum": 1, "maximum": limit},
                },
                "required": ["source_id", "first_line", "last_line"],
                "additionalProperties": False,
            }
        )
    if not variants:
        raise ValueError("Graph assessment has no original issue/tool evidence")
    return {"anyOf": variants}


def graph_assessment_schema(schema: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Require every original response and restrict each row to its earlier sources."""
    messages, start = payload["public_messages"], payload["new_messages_start"]
    context = graph_assessment_context(messages, start)
    if any(payload.get(key) != value for key, value in context.items()):
        raise ValueError("Graph assessment evidence index differs from original public messages")
    result = deepcopy(schema)
    definitions = result["$defs"]
    sources = context["indexed_public_evidence"]
    definitions["IndexedGraphEvidence"] = _source_schema(sources)
    properties = {}
    for key, scope in context["grounding_scopes"].items():
        row = deepcopy(definitions["GroundingJudgment"])
        row["properties"]["assistant_index"] = {
            "type": "integer",
            "const": scope["assistant_index"],
        }
        earlier = [s for s in sources if s["source_id"] in scope["earlier_source_ids"]]
        row["properties"]["evidence"]["items"] = _source_schema(earlier)
        properties[key] = row
    result["properties"]["grounding"] = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return result


def resolve_graph_evidence(
    evidence: IndexedGraphEvidence, messages: list[dict[str, Any]], before: int
) -> tuple[int, str]:
    """Resolve original line spans; references do not prove semantic entailment."""
    source = next(
        (
            row
            for row, _ in fact_evidence_sources(messages)
            if row["source_id"] == evidence.source_id
            and row["role"] in {"user", "tool"}
            and row["source_kind"] == "observation"
        ),
        None,
    )
    if source is None or source["message_index"] >= before:
        raise ValueError("Graph evidence is unavailable, future or not an original observation")
    quote = selected_fact_quote(
        PublicFactQuote(message_index=source["message_index"], **evidence.model_dump()), messages
    )
    if not quote.strip():
        raise ValueError("Graph evidence selected no substantive original lines")
    return source["message_index"], quote
