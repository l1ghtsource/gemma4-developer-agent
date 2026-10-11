import json
from pathlib import Path

from scripts.runtime.research_state import write_json


def validate_thought_history(case: Path, thinking_budget: int) -> None:
    """Require generated reasoning, omitted history and preserved full usage in a real probe."""
    if (
        isinstance(thinking_budget, bool)
        or not isinstance(thinking_budget, int)
        or thinking_budget <= 0
    ):
        raise ValueError("Thought history probe requires a positive thinking budget")
    requests = [json.loads(s) for s in (case / "http_requests.jsonl").read_text().splitlines()]
    responses = [json.loads(s) for s in (case / "http_responses.jsonl").read_text().splitlines()]
    clock = json.loads((case / "l4_clock.json").read_text())
    observation = json.loads((case / "observation.json").read_text())
    trace = next((case / "evaluator/traces").glob("trace_*.json"))
    steps = json.loads(trace.read_text())["steps"]
    errors = []
    agents = [r for r in requests if r["request_kind"] == "agent"]
    if len(agents) < 2:
        errors.append("No second agent request exercised thought history")
    if any(
        r["request"].get("chat_template_kwargs", {}).get("enable_thinking") is not True
        or r["request"].get("thinking_token_budget") != thinking_budget
        for r in requests
    ):
        errors.append("Effective reasoning mode or allowance differs")
    exposed = [
        r["request_number"]
        for r in agents
        if any(
            m.get("reasoning") or m.get("reasoning_content")
            for m in r["request"].get("messages", [])
            if m.get("role") == "assistant"
        )
    ]
    if exposed:
        errors.append("Prior thoughts remained in assistant messages")
    if any(s.get("extra", {}).get("event_type") == "thinking" for s in steps):
        errors.append("Thought parts remained in the SDK trace")
    agent_numbers = {r["request_number"] for r in agents}
    generated = []
    returned_tools = set()
    for row in responses:
        if row["request_number"] not in agent_numbers or row.get("status") != 200:
            continue
        for choice in row.get("choices") or []:
            message = choice.get("message") or {}
            if message.get("reasoning") or message.get("reasoning_content"):
                generated.append(row["request_number"])
            returned_tools.update(t["id"] for t in message.get("tool_calls") or [])
    exercised = [n for n in generated if any(r["request_number"] > n for r in agents)]
    if not exercised:
        errors.append("No generated reasoning exercised omission before a later agent request")
    tool_results = {
        m.get("tool_call_id")
        for r in agents[1:]
        for m in r["request"].get("messages", [])
        if m.get("role") == "tool" and m.get("content")
    }
    if not returned_tools.intersection(tool_results):
        errors.append("No visible tool result survived in a later agent request")
    complete_responses = all(
        r.get("status") == 200
        and not r.get("error")
        and isinstance((r.get("usage") or {}).get("completion_tokens"), int)
        and not isinstance(r["usage"]["completion_tokens"], bool)
        and r["usage"]["completion_tokens"] > 0
        for r in responses
    )
    output = sum(r["usage"]["completion_tokens"] for r in responses) if complete_responses else None
    clock_output = sum(c["output_tokens"] for c in clock["calls"])
    if (
        not responses
        or not complete_responses
        or len(requests) != len(responses)
        or len({r["request_number"] for r in requests}) != len(requests)
        or len({r["request_number"] for r in responses}) != len(responses)
        or {r["request_number"] for r in requests} != {r["request_number"] for r in responses}
        or not clock["complete"]
        or not observation["l4_clock_complete"]
        or output != clock_output
        or output != observation["output_tokens"]
    ):
        errors.append("Full generated usage was not retained across HTTP, clock and observation")
    write_json(
        case / "thought_history_integrity.json",
        {
            "thinking_budget": thinking_budget,
            "agent_requests": len(agents),
            "generated_reasoning_requests": sorted(set(generated)),
            "history_exercised_reasoning_requests": sorted(set(exercised)),
            "exposed_history_requests": exposed,
            "retained_tool_result_ids": sorted(returned_tools.intersection(tool_results)),
            "http_output_tokens": output,
            "clock_output_tokens": clock_output,
            "errors": errors,
            "passed": not errors,
            "limitation": "Technical mechanism gate only. Full issue, public behavior and sampling are checked separately. Omission does not disable reasoning or cap official compaction; quality, retention and runtime require matched research outcomes.",
        },
    )
    if errors:
        raise ValueError("Thought history compatibility failed: " + "; ".join(errors))
