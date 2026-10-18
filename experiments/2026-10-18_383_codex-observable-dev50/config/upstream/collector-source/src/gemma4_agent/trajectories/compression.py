import json
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from unidiff import PatchSet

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
        "successful_rollout": {
            "executed_tools": rollout.get("executed_tools", []),
            "reasoning_by_call": rollout.get("reasoning_by_call", []),
            "final_production_patch": rollout.get("final_production_patch"),
            "note": "Complete actual execution ledger and saved reasoning; duplicated ADK prompt history is omitted. Tool results are unmodified.",
        },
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


def fit_request(
    request: list[dict[str, str]],
    count_tokens: Callable[[list[dict[str, str]]], int],
    limit: int,
) -> list[dict[str, str]]:
    """Select whole actual ledger records when the full teacher exceeds context."""
    if count_tokens(request) <= limit:
        return request
    fitted = deepcopy(request)
    payload = json.loads(fitted[1]["content"])
    rollout = payload["successful_rollout"]
    ledger = rollout["executed_tools"]
    patch = rollout["final_production_patch"]
    if not patch:
        raise ValueError("Oversized compression requires the verified final patch")
    paths = {file.path for file in PatchSet(patch)}
    seen = set()
    candidates = []
    for index, row in enumerate(ledger):
        identity = json.dumps(
            {key: row.get(key) for key in ("tool", "arguments", "result")}, sort_keys=True
        )
        if identity in seen:
            continue
        seen.add(identity)
        filepath = str(row.get("arguments", {}).get("filepath", "")).removeprefix("/workspace/")
        score = 0 if row["tool"] == "read_file" and filepath in paths else 1
        if filepath not in paths:
            score = 2 if any(path in identity for path in paths) else 3
        candidates.append((score, index))
    ranked = [index for _, index in sorted(candidates)]
    rollout["reasoning_by_call"] = []
    rollout["note"] = (
        "The complete original is preserved separately. Oversized input omits reasoning and selects whole, unmodified actual tool records, prioritizing final-patch paths. No observations are rewritten."
    )

    def candidate(size: int) -> list[dict[str, str]]:
        indices = sorted(ranked[:size])
        rollout["executed_tools"] = [ledger[index] for index in indices]
        rollout["selected_source_indices"] = indices
        rollout["omitted_source_records"] = len(ledger) - len(indices)
        fitted[1]["content"] = json.dumps(payload, ensure_ascii=False)
        return fitted

    if count_tokens(candidate(0)) > limit:
        raise ValueError("Issue, verified patch and declarations alone exceed compressor context")
    low, high = 0, len(ranked)
    while low < high:
        middle = (low + high + 1) // 2
        if count_tokens(candidate(middle)) <= limit:
            low = middle
        else:
            high = middle - 1
    return candidate(low)
