import json
from typing import Any

from gemma4_agent.trajectories.contracts import CompactPlan, StudentLimits

COMPRESSION_POLICY = """You distil a successful coding rollout into a short executable action plan.
Return exactly a JSON object with keys steps and final. Each step has ONLY:
analysis (a brief intention), tool_name, arguments (a JSON object).
Never output tool observations, tool results, test labels or invented execution output.
The executor will run every action again from the original clean base repository.
Use only the supplied tool names and exact argument schemas. End with submit_patch.
Keep the verified implementation behavior, exact API names, types, error messages,
defaults, consumers and edge cases. Do not change tests, build files or dependencies.
Keep enough actual source reads to ground edits. Use concise unique exact edits or
small source writes; remove failed attempts, redundant reads and repeated edits.
analysis describes the next action, not future results or knowledge from later tools.
Do not claim a test passed until an earlier executed observation establishes it.
At most one bounded compile/import or issue-grounded behavior check is normally enough.
Do not include old absolute paths, container IDs, scratch state or evaluator data.
Tool-call arguments must survive execution in a fresh /workspace. Escape JSON correctly.
Do not use a shell command to insert fake tool observations or bypass the executor.
"""


def compression_request(
    issue: str,
    rollout: dict[str, Any],
    tools: list[dict[str, Any]],
    limits: StudentLimits,
    attempt: int,
    previous_error: str | None,
) -> list[dict[str, str]]:
    strategy = (
        "Keep a minimal dependency-closed subsequence of successful source reads, edits and checks."
        if attempt % 2 == 0
        else "Reconstruct one direct implementation from the original base; combine repeated edits without losing callers or defaults."
    )
    payload = {
        "original_issue": issue,
        "successful_rollout": rollout,
        "allowed_tools": tools,
        "limits_measured_with_Gemma_tokenizer": limits.model_dump(),
        "strategy": strategy,
        "previous_replay_or_budget_error": previous_error,
        "important": "Previous error contains executor/budget diagnostics only; no withheld verifier output is supplied.",
    }
    return [
        {"role": "system", "content": COMPRESSION_POLICY},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_plan(content: str, allowed: set[str], limits: StudentLimits) -> CompactPlan:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    plan = CompactPlan.model_validate_json(stripped)
    if len(plan.steps) > limits.tool_calls:
        raise ValueError("Compression exceeds the tool budget before replay")
    if plan.steps[-1].tool_name != "submit_patch":
        raise ValueError("Compact plans must terminate with submit_patch")
    if any(step.tool_name not in allowed for step in plan.steps):
        raise ValueError("Compression introduced an unsupported tool")
    if any(step.tool_name == "submit_patch" for step in plan.steps[:-1]):
        raise ValueError("Submission must be the final tool action")
    return plan
