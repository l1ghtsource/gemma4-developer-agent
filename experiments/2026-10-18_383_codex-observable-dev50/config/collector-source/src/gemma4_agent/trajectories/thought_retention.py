import hashlib
from copy import deepcopy
from typing import Any, Literal

from gemma4_agent.trajectories.contracts import json_digest

type ThoughtRetention = Literal["all", "omit_private_narration_v1"]

PRIVATE_NARRATION_MARKERS = (
    "reference fix",
    "reference patch",
    "reference solution",
    "reference logic",
    "provided reference",
    "private_production_reference",
)


def retained_guided_thoughts(
    original: list[dict[str, Any]], profile: ThoughtRetention
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Omit whole original thought fields; never rewrite text, actions or observations."""
    projected = deepcopy(original)
    if profile == "all":
        return projected, None
    if profile != "omit_private_narration_v1":
        raise ValueError("Unsupported thought retention profile")
    omitted = []
    for index, message in enumerate(original):
        if message["role"] != "assistant":
            continue
        if any(
            marker in (message.get("content") or "").lower() for marker in PRIVATE_NARRATION_MARKERS
        ):
            raise ValueError("Private-reference narration remains in assistant content")
        reasoning = message.get("reasoning_content") or ""
        markers = [marker for marker in PRIVATE_NARRATION_MARKERS if marker in reasoning.lower()]
        if markers:
            del projected[index]["reasoning_content"]
            omitted.append(
                {
                    "message_index": index,
                    "field": "reasoning_content",
                    "original_utf8_sha256": hashlib.sha256(reasoning.encode()).hexdigest(),
                    "matched_literal_markers": markers,
                }
            )
    return projected, {
        "schema": "whole_thought_retention_v1",
        "profile": profile,
        "source_messages_sha256": json_digest(original),
        "projected_messages_sha256": json_digest(projected),
        "omitted_original_fields": omitted,
        "text_rewritten": False,
        "actions_or_observations_removed": False,
        "final_content_unchanged": True,
        "finite_literal_rule_not_general_private_dependence_detection": True,
        "fresh_replay_and_all_quality_gates_required": True,
    }
