import json
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, write_json
from gemma4_agent.trajectories.factual import (
    FactualInventory,
    factual_request,
    inventory_observations,
)
from gemma4_agent.trajectories.provider import structured_call
from gemma4_agent.trajectories.structured import check_structured_request, parse_stage_record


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
) -> None:
    scopes = factual_scopes(messages, granularity)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "scopes.json", {"granularity": granularity, "message_indices": scopes})
    for index in scopes:
        stage = directory if index is None else directory / f"message-{index}"
        text, usage = await structured_call(
            config, stage, factual_request(issue, messages, policy, message_index=index)
        )
        if not usage["usage_complete"]:
            raise ValueError("Factual review has incomplete provider usage")
        inventory = parse_stage_record(FactualInventory, text)
        prefix = messages if index is None else messages[: index + 1]
        observations = inventory_observations(inventory, prefix, message_index=index)
        write_json(stage / "deterministic-probes.json", observations)


def audit_facts(
    config: CollectionConfig,
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    directory: Path,
    *,
    granularity: Literal["trajectory", "message"] = "trajectory",
) -> None:
    from gemma4_agent.trajectories.natural_factory import audit_review_answer

    scopes = factual_scopes(messages, granularity)
    if json.loads((directory / "scopes.json").read_text()) != {
        "granularity": granularity,
        "message_indices": scopes,
    }:
        raise ValueError("Factual review omitted, reordered or changed a declared scope")
    for index in scopes:
        stage = directory if index is None else directory / f"message-{index}"
        expected = factual_request(issue, messages, policy, message_index=index)
        if json.loads((stage / "effective_request.json").read_text()) != expected:
            raise ValueError("Executable critic saw different or future public evidence")
        check_structured_request(stage, config)
        check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
        audit_review_answer(stage)
        inventory = parse_stage_record(FactualInventory, (stage / "answer.txt").read_text())
        prefix = messages if index is None else messages[: index + 1]
        observations = inventory_observations(inventory, prefix, message_index=index)
        if json.loads((stage / "deterministic-probes.json").read_text()) != observations:
            raise ValueError("Deterministic factual observations changed")
