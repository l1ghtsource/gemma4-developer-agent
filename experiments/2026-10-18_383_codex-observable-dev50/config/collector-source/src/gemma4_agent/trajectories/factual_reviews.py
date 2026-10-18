import json
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.contracts import CollectionConfig, write_json
from gemma4_agent.trajectories.factual_compilation import parse_factual_inventory
from gemma4_agent.trajectories.factual_stage import (
    audit_factual_stage,
    call_factual_stage,
    factual_stage_observations,
)


def factual_scopes(
    messages: list[dict[str, Any]], granularity: Literal["trajectory", "message"]
) -> list[int | None]:
    """Cover every substantive actual response without supplying its future observations."""
    if granularity == "trajectory":
        return [None]
    if granularity != "message":
        raise ValueError("Unknown factual review granularity")
    indices: list[int | None] = [
        index
        for index, message in enumerate(messages)
        if message["role"] == "assistant"
        and (message.get("content", "").strip() or message.get("reasoning_content", "").strip())
    ]
    if not indices:
        raise ValueError("Message factual review needs an actual substantive response")
    return indices


async def review_facts(
    config: CollectionConfig,
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    directory: Path,
    *,
    granularity: Literal["trajectory", "message"] = "trajectory",
    evidence_brief: bool = False,
    assertion_review: bool = False,
) -> None:
    scopes = factual_scopes(messages, granularity)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "scopes.json", {"granularity": granularity, "message_indices": scopes})
    for index in scopes:
        stage = directory if index is None else directory / f"message-{index}"
        text, usage = await call_factual_stage(
            config,
            issue,
            messages,
            policy,
            stage,
            message_index=index,
            evidence_brief=evidence_brief,
            assertion_review=assertion_review,
        )
        if not usage["usage_complete"]:
            raise ValueError("Factual review has incomplete provider usage")
        inventory = parse_factual_inventory(
            text,
            messages,
            message_index=index,
            complete_compilation=assertion_review,
        )
        prefix = messages if index is None else messages[: index + 1]
        observations = factual_stage_observations(
            inventory, prefix, stage, message_index=index, assertion_review=assertion_review
        )
        write_json(stage / "deterministic-probes.json", observations)


def audit_facts(
    config: CollectionConfig,
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    directory: Path,
    *,
    granularity: Literal["trajectory", "message"] = "trajectory",
    evidence_brief: bool = False,
    assertion_review: bool = False,
) -> None:
    scopes = factual_scopes(messages, granularity)
    if json.loads((directory / "scopes.json").read_text()) != {
        "granularity": granularity,
        "message_indices": scopes,
    }:
        raise ValueError("Factual review omitted, reordered or changed a declared scope")
    for index in scopes:
        stage = directory if index is None else directory / f"message-{index}"
        inventory = audit_factual_stage(
            config,
            issue,
            messages,
            policy,
            stage,
            message_index=index,
            evidence_brief=evidence_brief,
            assertion_review=assertion_review,
        )
        prefix = messages if index is None else messages[: index + 1]
        observations = factual_stage_observations(
            inventory, prefix, stage, message_index=index, assertion_review=assertion_review
        )
        if json.loads((stage / "deterministic-probes.json").read_text()) != observations:
            raise ValueError("Deterministic factual observations changed")
