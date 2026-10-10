import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import mentions_hidden_tests, reads_before_edits
from gemma4_agent.traces.cost import DEFAULT_LIMITS, BudgetLimits, TraceCost, budget_violations
from gemma4_agent.traces.harness import Phase1Result, compaction_prefix, run_phase1
from gemma4_agent.traces.scripted_model import ScriptedModel, vllm_counters
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory

FALLBACK_FINAL_TEXT = "The fix is implemented and the patch is submitted."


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
    return Acceptance(not reasons, tuple(reasons))


async def replay(
    task: TaskRecord, trajectory: Trajectory, submission: Path, output: Path, port: int
) -> tuple[Phase1Result, ScriptedModel]:
    """Re-execute fixed model actions through the official harness and real tools."""
    count_prompt, count_completion = vllm_counters(port)
    model = ScriptedModel(
        scripted_messages(trajectory), count_prompt, count_completion, compaction_prefix()
    )
    result = await run_phase1(task, submission, output, port, transport=model.transport())
    return result, model
