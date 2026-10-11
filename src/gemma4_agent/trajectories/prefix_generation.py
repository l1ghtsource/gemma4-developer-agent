import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import Field

from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactPlan,
    StrictRecord,
    write_json,
)


class ActionIntention(StrictRecord):
    analysis: str = Field(min_length=1, max_length=1000)


class FinalSummary(StrictRecord):
    final: str = Field(min_length=1, max_length=2000)


def rationale_request(
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    index: int,
    policy: str,
) -> list[dict[str, str]]:
    """Withhold selector prose, pending results, future steps and private teaching inputs."""
    if len(ledger) != len(plan.steps) or not 0 <= index <= len(plan.steps):
        raise ValueError("Prefix annotation needs the complete matching fresh ledger")
    if any(
        row["tool"] != step.tool_name or row["arguments"] != step.arguments
        for row, step in zip(ledger, plan.steps, strict=True)
    ):
        raise ValueError("Prefix annotation plan differs from freshly executed actions")
    final = index == len(plan.steps)
    payload = {
        "original_issue": issue,
        "prior_executed_actions_and_observations": [
            {key: row[key] for key in ("tool", "arguments", "result")} for row in ledger[:index]
        ],
        "pending_action": {"kind": "final_summary"}
        if final
        else {
            "tool_name": plan.steps[index].tool_name,
            "arguments": plan.steps[index].arguments,
        },
        "output_schema": (FinalSummary if final else ActionIntention).model_json_schema(),
        "timing": "All supplied actions have completed. Summarize only their observations."
        if final
        else "Write an intention BEFORE the pending action. Its result and all future actions are unavailable.",
    }
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def annotated_plan(plan: CompactPlan, answers: list[dict[str, Any]]) -> CompactPlan:
    """Only replace intentions/final text; preserve selected tool arguments and order."""
    if len(answers) != len(plan.steps) + 1:
        raise ValueError("Missing prefix-only annotations")
    steps = [
        step.model_copy(
            deep=True, update={"analysis": ActionIntention.model_validate(answer).analysis}
        )
        for step, answer in zip(plan.steps, answers[:-1], strict=True)
    ]
    return CompactPlan(steps=steps, final=FinalSummary.model_validate(answers[-1]).final)


def annotated_messages(messages: list[dict[str, Any]], plan: CompactPlan) -> list[dict[str, Any]]:
    """Keep every actual observation/call intact when adding the separately generated prose."""
    result = deepcopy(messages)
    action_index = 0
    for message in result[2:]:
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls")
        if not calls:
            raise ValueError("Annotate replay messages before appending any final summary")
        if len(calls) != 1 or action_index >= len(plan.steps):
            raise ValueError("Prefix annotation requires one recorded call per action")
        function = calls[0]["function"]
        arguments = function["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        step = plan.steps[action_index]
        if function["name"] != step.tool_name or arguments != step.arguments:
            raise ValueError("Prefix annotation cannot alter executed tool arguments")
        message["reasoning_content"] = step.analysis
        action_index += 1
    if action_index != len(plan.steps):
        raise ValueError("Missing recorded tool actions")
    result.append({"role": "assistant", "content": plan.final})
    return result


async def generate_rationales(
    config: CollectionConfig,
    directory: Path,
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    policy: str,
) -> CompactPlan:
    """Cost each isolated annotation request, retaining failures and original selector output."""
    from gemma4_agent.trajectories.provider import structured_call

    answers = []
    for index in range(len(plan.steps) + 1):
        text, _ = await structured_call(
            config,
            directory / f"step-{index}",
            rationale_request(issue, ledger, plan, index, policy),
        )
        answer = (
            FinalSummary.model_validate_json(text)
            if index == len(plan.steps)
            else ActionIntention.model_validate_json(text)
        )
        answers.append(answer.model_dump())
        write_json(directory / "result.json", answers)
    return annotated_plan(plan, answers)


def audit_rationales(
    directory: Path,
    issue: str,
    ledger: list[dict[str, Any]],
    selected: CompactPlan,
    policy: str,
) -> CompactPlan:
    """Rebuild annotations from complete provider journals and exact prefix-only inputs."""
    from gemma4_agent.trajectories.audit import check_provider_lineage

    answers = json.loads((directory / "result.json").read_text())
    for index in range(len(selected.steps) + 1):
        stage = directory / f"step-{index}"
        check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
        expected = rationale_request(issue, ledger, selected, index, policy)
        if expected != json.loads((stage / "effective_request.json").read_text()):
            raise ValueError("Annotation writer received changed prefix or future evidence")
        if (
            index >= len(answers)
            or json.loads((stage / "answer.txt").read_text()) != answers[index]
        ):
            raise ValueError("Annotation differs from the actual provider answer")
    return annotated_plan(selected, answers)
