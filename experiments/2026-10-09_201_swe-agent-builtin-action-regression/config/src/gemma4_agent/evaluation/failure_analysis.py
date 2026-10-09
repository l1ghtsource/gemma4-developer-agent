import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def decode_observation(value: str) -> dict[str, Any]:
    for _ in range(3):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return {}
        if isinstance(decoded, dict):
            return decoded
        if not isinstance(decoded, str):
            return {}
        value = decoded
    return {}


def trace_features(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure observed actions; these signals do not establish causal failure labels."""
    seen: set[str] = set()
    repeated: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    authors: Counter[str] = Counter()
    failures = []
    actions = []
    first_edit = None
    full_reads = 0
    for step in steps:
        for call in step.get("tool_calls", []):
            identity = call["tool_call_id"]
            if identity in seen:
                continue
            seen.add(identity)
            name, args = call["function_name"], call.get("arguments", {})
            author = call.get("extra", {}).get("author", step.get("extra", {}).get("author"))
            tools[name] += 1
            authors[author or "unknown"] += 1
            repeated[name + json.dumps(args, sort_keys=True)] += 1
            if name == "read_file" and not args.get("start_line") and not args.get("end_line"):
                full_reads += 1
            command = str(args.get("command", ""))
            edited = name in {"edit_file", "write_file"} or bool(
                re.search(
                    r"apply_patch|sed\s+-i|\.write_text\(|open\([^\n]+['\"]w|cat[^\n]+>\s*\S",
                    command,
                )
            )
            if edited and first_edit is None:
                first_edit = len(actions)
            observation = decode_observation(step.get("observation", {}).get("content", ""))
            error = observation.get("status") in {"error", "failed"} or bool(
                observation.get("exit_code", 0)
            )
            if error:
                failures.append({"tool": name, "args": args, "response": str(observation)[:500]})
            actions.append(
                {
                    "tool": name,
                    "author": author,
                    "args": args,
                    "message": step.get("message", "")[:550],
                }
            )
    return {
        "tool_counts": dict(tools),
        "author_counts": dict(authors),
        "first_edit_action_index": first_edit,
        "full_file_reads": full_reads,
        "repeated_actions": sum(
            max(0, n - 1) for k, n in repeated.items() if not k.startswith("get_status")
        ),
        "tool_failures": failures,
        "first_actions": actions[:4],
        "last_actions": actions[-4:],
    }


def analyze_case(directory: Path) -> dict[str, Any]:
    observation = json.loads((directory / "observation.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    traces = list((directory / "evaluator/traces").glob("trace_*.json"))
    steps = json.loads(traces[0].read_text())["steps"] if traces else []
    requests = [
        json.loads(line) for line in (directory / "http_requests.jsonl").read_text().splitlines()
    ]
    responses = {
        row["request_number"]: row
        for line in (directory / "http_responses.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    compact = [r for r in requests if r["request_kind"] == "official_compaction"]
    compact_output = sum(
        (responses.get(r["request_number"], {}).get("usage") or {}).get("completion_tokens", 0)
        for r in compact
    )
    paths = re.findall(r"^diff --git a/(.*?) b/", result.get("agent_patch", ""), re.MULTILINE)
    error = observation.get("error") or ""
    return {
        "instance_id": observation["instance_id"],
        "outcome": observation["outcome"],
        "output_tokens": observation["output_tokens"],
        "n_model_calls": observation["n_model_calls"],
        "l4_clock_complete": observation["l4_clock_complete"],
        "patch_paths": paths,
        "non_scaffold_patch": any(p not in {"pytest.ini", "conftest.py"} for p in paths),
        "compaction_calls": len(compact),
        "compaction_output_tokens_observed": compact_output,
        "context_overflow": "ContextWindowExceeded" in error,
        "verification_patch_conflict": error.startswith("Failed to apply test_patch"),
        "unknown_tool": "not found" in error and "Tool '" in error,
        "error_excerpt": error[:300],
        **trace_features(steps),
    }


def analyze_run(run: Path) -> dict[str, Any]:
    rows = [analyze_case(p.parent) for p in sorted((run / "artifacts").glob("*/observation.json"))]
    groups = {}
    for outcome in sorted({r["outcome"] for r in rows}):
        items = [r for r in rows if r["outcome"] == outcome]
        edited = [
            r["first_edit_action_index"] for r in items if r["first_edit_action_index"] is not None
        ]
        groups[outcome] = {
            "n": len(items),
            "non_scaffold_patch": sum(r["non_scaffold_patch"] for r in items),
            "no_observed_edit": sum(r["first_edit_action_index"] is None for r in items),
            "median_actions_before_edit": statistics.median(edited) if edited else None,
            "mean_output_tokens": statistics.mean(r["output_tokens"] for r in items),
            "mean_model_calls": statistics.mean(r["n_model_calls"] for r in items),
            "compaction_cases": sum(r["compaction_calls"] > 0 for r in items),
            "compaction_calls": sum(r["compaction_calls"] for r in items),
            "compaction_output_tokens_observed": sum(
                r["compaction_output_tokens_observed"] for r in items
            ),
            "full_file_reads": sum(r["full_file_reads"] for r in items),
            "repeated_actions": sum(r["repeated_actions"] for r in items),
            "tool_failures": sum(len(r["tool_failures"]) for r in items),
            "author_action_counts": dict(
                sum((Counter(r["author_counts"]) for r in items), Counter())
            ),
        }
    return {
        "run": run.name,
        "method": json.loads((run / "run.json").read_text())["method"],
        "n": len(rows),
        "groups": groups,
        "cases": rows,
        "limitations": "Observed heuristic signals, not causal root-cause labels. Missing responses cannot supply token usage. Non-scaffold patch excludes pytest.ini/conftest.py only; it does not prove a correct source fix.",
    }
