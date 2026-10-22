import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import mentions_hidden_tests, reads_before_edits, tool_error
from gemma4_agent.traces.cost import DEFAULT_LIMITS, BudgetLimits, TraceCost, budget_violations
from gemma4_agent.traces.harness import Phase1Result, compaction_prefix, run_phase1
from gemma4_agent.traces.scripted_model import ScriptedModel, vllm_counters, vllm_summarizer
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory

FALLBACK_FINAL_TEXT = "The fix is implemented and the patch is submitted."
LIMIT_ERRORS = frozenset({"BudgetExceeded", "TimeoutExceeded"})


def scripted_messages(trajectory: Trajectory) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for step in trajectory.steps:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": step.content or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in step.tool_calls
            ],
        }
        if step.reasoning:
            message[trajectory.reasoning_key] = step.reasoning
        messages.append(message)
    messages.append({"role": "assistant", "content": trajectory.final_text or FALLBACK_FINAL_TEXT})
    return messages


@dataclass(frozen=True)
class Acceptance:
    accepted: bool
    reasons: tuple[str, ...]


def acceptance(
    *,
    replay_complete: bool,
    resolved: bool,
    cost: TraceCost,
    trajectory: Trajectory,
    test_patch: str,
    limits: BudgetLimits = DEFAULT_LIMITS,
    usage_complete: bool = True,
    http_errors: tuple[str, ...] = (),
    action_reasons: tuple[str, ...] = (),
    leakage_reasons: tuple[str, ...] = (),
) -> Acceptance:
    reasons = [] if replay_complete else ["replay_failed"]
    if not resolved:
        reasons.append("verify_failed")
    reasons.extend("budget_" + name for name in budget_violations(cost, limits))
    if not usage_complete:
        reasons.append("usage_incomplete")
    if http_errors:
        reasons.append("http_sampling_error")
    if not reads_before_edits(trajectory):
        reasons.append("edit_without_read")
    if mentions_hidden_tests(trajectory, test_patch):
        reasons.append("hidden_test_mention")
    reasons.extend(leakage_reasons)
    reasons.extend(action_reasons)
    return Acceptance(not reasons, tuple(reasons))


def limit_failures(trajectory: Trajectory) -> list[str]:
    """Actions that a budget or a timeout stopped; they never count as done."""
    return [
        f"action_failed:{index}:{call.name}:{error}"
        for index, step in enumerate(trajectory.steps)
        for call, result in zip(step.tool_calls, step.observations, strict=True)
        if (error := tool_error(result)) in LIMIT_ERRORS
    ]


def action_failures(source: Trajectory, replayed: Trajectory) -> list[str]:
    """Replayed actions that are missing, differ, or failed where the source action did not."""
    reasons: list[str] = []
    for index, step in enumerate(source.steps):
        again = replayed.steps[index] if index < len(replayed.steps) else None
        if again is None or [c.name for c in again.tool_calls] != [c.name for c in step.tool_calls]:
            reasons.append(f"action_mismatch:{index}")
            break
        for call, before, after in zip(
            step.tool_calls, step.observations, again.observations, strict=True
        ):
            error = tool_error(after)
            if error is not None and (error in LIMIT_ERRORS or error != tool_error(before)):
                reasons.append(f"action_failed:{index}:{call.name}:{error}")
    return reasons


async def replay(
    task: TaskRecord, trajectory: Trajectory, submission: Path, output: Path, port: int
) -> tuple[Phase1Result, ScriptedModel]:
    """Re-execute fixed model actions through the official harness and real tools."""
    count_prompt, count_completion = vllm_counters(port)
    model = ScriptedModel(
        scripted_messages(trajectory),
        count_prompt,
        count_completion,
        compaction_prefix(),
        summarize=vllm_summarizer(port),
    )
    result = await run_phase1(task, submission, output, port, transport=model.transport())
    return result, model
