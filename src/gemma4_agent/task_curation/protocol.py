from typing import Literal

from gemma4_agent.task_curation.failures import TechnicalFailure

Protocol = Literal[
    "repository_review_v3",
    "repository_review_v2",
    "repository_review_v1",
    "practical_review_v1",
    "simple_review_v1",
    "quoted_thinking_v1",
    "bounded_evidence_v2",
    "source_contract_v3",
    "scoped_contract_v4",
    "behavioral_contract_v5",
    "source_bound_behavioral_v6",
    "robust_source_v7",
    "compact_repair_v8",
    "preserved_issue_v9",
    "static_repair_v10",
    "bounded_repair_v11",
    "required_coverage_v12",
    "challenge_coverage_v13",
]


def validate_protocol(value: str) -> Protocol:
    if value == "repository_review_v3":
        return "repository_review_v3"
    if value == "repository_review_v2":
        return "repository_review_v2"
    if value == "repository_review_v1":
        return "repository_review_v1"
    if value == "practical_review_v1":
        return "practical_review_v1"
    if value == "simple_review_v1":
        return "simple_review_v1"
    if value == "quoted_thinking_v1":
        return "quoted_thinking_v1"
    if value == "bounded_evidence_v2":
        return "bounded_evidence_v2"
    if value == "source_contract_v3":
        return "source_contract_v3"
    if value == "scoped_contract_v4":
        return "scoped_contract_v4"
    if value == "behavioral_contract_v5":
        return "behavioral_contract_v5"
    if value == "source_bound_behavioral_v6":
        return "source_bound_behavioral_v6"
    if value == "robust_source_v7":
        return "robust_source_v7"
    if value == "compact_repair_v8":
        return "compact_repair_v8"
    if value == "preserved_issue_v9":
        return "preserved_issue_v9"
    if value == "static_repair_v10":
        return "static_repair_v10"
    if value == "bounded_repair_v11":
        return "bounded_repair_v11"
    if value == "required_coverage_v12":
        return "required_coverage_v12"
    if value == "challenge_coverage_v13":
        return "challenge_coverage_v13"
    raise ValueError("Unknown task curation protocol")


def completion_budget(prompt_tokens: int, requested: int, context: int, protocol: Protocol) -> int:
    """Reserve complete source evidence and 1,024 tokens of serialization headroom."""
    available = context - prompt_tokens - 1024
    minimum = min(requested, 16384)
    if prompt_tokens < 0 or available < (
        minimum if protocol != "quoted_thinking_v1" else requested
    ):
        raise TechnicalFailure(
            "context_overflow",
            "Whole evidence and minimum answer budget exceed context; no truncation is allowed",
            prompt_tokens=prompt_tokens,
            output_cap=requested,
            context_cap=context,
            reserve=1024,
        )
    return min(requested, available) if protocol != "quoted_thinking_v1" else requested
