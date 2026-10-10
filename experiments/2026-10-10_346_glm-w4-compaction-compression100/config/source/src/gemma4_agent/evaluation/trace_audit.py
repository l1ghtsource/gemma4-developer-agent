import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from gemma4_agent.evaluation.failure_analysis import decode_observation

CONFIG_NAMES = {"pyproject.toml", "setup.cfg", "setup.py", "tox.ini", "pytest.ini", "conftest.py"}


def test_path(name: str) -> bool:
    path = Path(name)
    return bool(
        {"tests", "test"} & set(path.parts[:-1])
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
    )


def error_kind(tool: str, args: dict[str, Any], observation: dict[str, Any]) -> str | None:
    """Separate a search miss from a failed edit or verification observation."""
    details = observation.get("details", {})
    code = observation.get("exit_code", details.get("exit_code", 0))
    if tool == "run_skill_script":
        payload = decode_observation(observation.get("stdout", ""))
        if payload:
            code = payload.get("exit_code", code)
            if payload.get("changed") is False and (
                "matches" in payload or "exact_matches" in payload
            ):
                return "edit_mismatch"
            if payload.get("error") or payload.get("syntax_error"):
                observation = observation | {"status": "error", "skill_result": payload}
    text = json.dumps(observation)
    command = str(args.get("command", ""))
    if (
        not code
        and observation.get("status") not in {"error", "failed"}
        and not observation.get("error")
    ):
        return None
    if observation.get("error_code") in {"SKILL_NOT_FOUND", "SCRIPT_NOT_FOUND"}:
        return "skill_dispatch"
    if tool == "run_skill_script" and "execution time budget exceeded" in text.lower():
        return "skill_task_deadline"
    if observation.get("error_code") == "INVALID_ARGUMENTS" or re.search(
        r"mandatory input parameters|missing required|Argument .* is required|unexpected keyword argument",
        text,
    ):
        return "tool_schema" if tool != "run_command" else "command_error"
    for label, pattern in (
        ("syntax", r"SyntaxError|IndentationError|unterminated string|unexpected character"),
        ("collection", r"ERROR collecting|INTERNALERROR|ImportError while loading conftest"),
        ("missing_dependency", r"ModuleNotFoundError|No module named|ImportError"),
        ("fixture", r"fixture .* not found|FixtureLookupError"),
        ("wrong_path", r"No such file|FileNotFound|does not exist|not found in repository"),
        ("edit_mismatch", r"old_string|old_text|not found in file|exact_matches"),
        ("timeout", r"timed out|timeout|TimeoutExpired|execution time budget exceeded"),
        ("assertion", r"AssertionError|FAILED |assert "),
    ):
        if re.search(pattern, text, re.IGNORECASE):
            return label
    if tool == "run_command" and code == 1 and re.match(r"\s*(grep|rg|git grep)\b", command):
        return "search_miss"
    if tool in {"edit_file", "write_file", "run_skill_script"}:
        return "edit_or_skill_error"
    return "command_error"


def action_kind(tool: str, args: dict[str, Any]) -> str:
    if tool in {"edit_file", "write_file"}:
        return "edit"
    if tool in {"read_file", "load_skill_resource", "load_skill"}:
        return "read"
    if tool == "submit_patch":
        return "submit"
    if tool == "get_status":
        return "status"
    skill_args = args.get("args", [])
    if tool == "run_skill_script" and isinstance(skill_args, list) and skill_args:
        action = str(skill_args[0]).strip('"')
        if action != "exec":
            return {
                "replace": "edit",
                "edit": "edit",
                "create": "edit",
                "scratch": "scratch",
                "view": "read",
                "open": "read",
                "search": "search",
                "locate": "search",
                "review": "review",
            }.get(action, "skill")
        args = {"command": skill_args[1] if len(skill_args) > 1 else ""}
    command = str(args.get("command", ""))
    if re.search(r"gemma-tools\.py\s+(replace|create)\b", command):
        return "edit"
    if re.search(r"gemma-tools\.py\s+open\b", command):
        return "read"
    if re.search(r"gemma-tools\.py\s+locate\b", command):
        return "search"
    if re.search(r"gemma-tools\.py\s+review\b", command):
        return "review"
    if re.search(
        r"apply_patch|sed\s+-i|\.write_text\(|open\([^\n]+['\"]w|cat[^\n]+>\s*\S", command
    ):
        return "edit"
    if re.search(r"pytest|unittest|/tmp/.*\.py|repro|python3?\s+(-c|-)\b", command):
        return "verify"
    if re.search(r"git (diff|status)", command):
        return "review"
    if re.search(r"\b(grep|rg|find)\b|git ls-files", command):
        return "search"
    return "command"


def actions_from_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge repeated trace IDs, preferring the event with an actual observation."""
    by_id: dict[str, dict[str, Any]] = {}
    for step in steps:
        for call in step.get("tool_calls", []):
            key = str(call["tool_call_id"])
            if key in by_id and not step.get("observation"):
                continue
            args = call.get("arguments") or {}
            observation = decode_observation(step.get("observation", {}).get("content", ""))
            extra = call.get("extra", {})
            end = step.get("observation", {}).get("extra", {}).get("timestamp")
            start = extra.get("timestamp")
            tool = call["function_name"]
            by_id[key] = {
                "tool": tool,
                "args": args,
                "kind": action_kind(tool, args),
                "error_kind": error_kind(tool, args, observation),
                "wall_s": max(0, end - start) if end is not None and start is not None else None,
                "timestamp": start,
                "author": extra.get("author"),
                "observation_chars": len(step.get("observation", {}).get("content", "")),
                "response": str(observation)[:900],
                "stdout": str(
                    observation.get("stdout", observation.get("details", {}).get("stdout", ""))
                )[:900],
                "message": str(step.get("message", ""))[:400],
            }
    return list(by_id.values())


def patch_features(patch: str) -> dict[str, Any]:
    pieces = re.split(r"(?m)^diff --git a/", patch)[1:]
    files: list[dict[str, Any]] = []
    for piece in pieces:
        name = piece.split(" b/", 1)[0]
        lines = piece.splitlines()
        added = sum(line.startswith("+") and not line.startswith("+++") for line in lines)
        deleted = sum(line.startswith("-") and not line.startswith("---") for line in lines)
        files.append({"path": name, "added": added, "deleted": deleted})
    return {
        "files": files,
        "test_files": [f["path"] for f in files if test_path(f["path"])],
        "config_files": [f["path"] for f in files if Path(f["path"]).name in CONFIG_NAMES],
        "config_truncation": [
            f["path"]
            for f in files
            if Path(f["path"]).name in CONFIG_NAMES and f["deleted"] > max(25, 3 * f["added"])
        ],
        "conflict_markers": bool(re.search(r"(?m)^\+(<<<<<<<|=======|>>>>>>>)", patch)),
        "added": sum(f["added"] for f in files),
        "deleted": sum(f["deleted"] for f in files),
    }


def audit_case(directory: Path) -> dict[str, Any]:
    row = json.loads((directory / "observation.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    trace_files = sorted((directory / "evaluator/traces").glob("trace_*.json"))
    steps = json.loads(trace_files[0].read_text())["steps"] if trace_files else []
    actions = actions_from_steps(steps)
    clock = json.loads((directory / "l4_clock.json").read_text())
    responses = [
        json.loads(s) for s in (directory / "http_responses.jsonl").read_text().splitlines()
    ]
    kinds = []
    request_chars = []
    for line in (directory / "http_requests.jsonl").read_text().splitlines():
        request = json.loads(line)
        kinds.append(request["request_kind"])
        request_chars.append(len(line))
    compact_numbers = {i + 1 for i, kind in enumerate(kinds) if kind == "official_compaction"}
    compact_tokens = sum(
        (r.get("usage") or {}).get("completion_tokens", 0)
        for r in responses
        if r["request_number"] in compact_numbers
    )
    first_edit = next((i for i, a in enumerate(actions) if a["kind"] == "edit"), None)
    first_submit = next((i for i, a in enumerate(actions) if a["kind"] == "submit"), None)
    fingerprints = Counter(a["tool"] + json.dumps(a["args"], sort_keys=True) for a in actions)
    final_output = result.get("test_output") or ""
    costs = [call["l4_s"] for call in clock["calls"]]
    counts = Counter(a["kind"] for a in actions)
    errors = Counter(a["error_kind"] for a in actions if a["error_kind"])
    patch = patch_features(result.get("agent_patch") or "")
    source_paths = {
        f["path"]
        for f in patch["files"]
        if not test_path(f["path"]) and Path(f["path"]).name not in CONFIG_NAMES
    }
    source_edits = [
        i
        for i, a in enumerate(actions)
        if a["kind"] == "edit" and any(path in json.dumps(a["args"]) for path in source_paths)
    ]
    first_source_edit = source_edits[0] if source_edits else None
    source_edit_time = (
        actions[first_source_edit]["timestamp"] if first_source_edit is not None else None
    )
    before_source = [
        r for r in responses if source_edit_time is None or r["time"] <= source_edit_time
    ]
    signal = []
    if row["outcome"] == "timeout" and first_edit is None:
        signal.append("no_edit_before_timeout")
    if errors["edit_mismatch"] or errors["edit_or_skill_error"] or errors["tool_schema"]:
        signal.append("edit_contract")
    if errors["skill_task_deadline"]:
        signal.append("skill_task_deadline")
    if errors["syntax"] or patch["conflict_markers"] or "SyntaxError" in final_output:
        signal.append("invalid_source")
    if "ContextWindowExceeded" in (row.get("error") or ""):
        signal.append("initial_context" if not costs else "context_growth")
    if "Failed to apply test_patch" in (row.get("error") or ""):
        signal.append("verification_patch_conflict")
    if patch["config_truncation"]:
        signal.append("config_truncation")
    if patch["test_files"]:
        signal.append("test_modification")
    if errors["fixture"] + errors["missing_dependency"] + errors["collection"] > 1:
        signal.append("verification_setup_loop")
    if first_submit is not None and len(actions) > first_submit + 1:
        signal.append("post_submission_actions")
    if not row["l4_clock_complete"]:
        signal.append("incomplete_cost")
    return {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "outcome": row["outcome"],
        "resolved": row["resolved"],
        "signals": signal,
        "error": row.get("error"),
        "evaluator_excerpt": final_output[-1800:],
        "first_edit": first_edit,
        "first_source_edit": first_source_edit,
        "output_before_source_edit": sum(
            (r.get("usage") or {}).get("completion_tokens", 0) for r in before_source
        ),
        "first_submit": first_submit,
        "post_submit_actions": len(actions) - first_submit - 1 if first_submit is not None else 0,
        "tool_categories": dict(counts),
        "tool_errors": dict(errors),
        "repeat_actions": sum(max(0, n - 1) for n in fingerprints.values()),
        "tool_wall_s": sum(a["wall_s"] or 0 for a in actions),
        "full_reads": sum(
            a["tool"] == "read_file"
            and not a["args"].get("start_line")
            and not a["args"].get("end_line")
            for a in actions
        ),
        "large_observations": sum(a["observation_chars"] > 4500 for a in actions),
        "max_request_chars": max(request_chars, default=0),
        "model_calls": len(costs),
        "model_l4_s": sum(costs),
        "model_l4_max_call_s": max(costs, default=0),
        "output_tokens": row["output_tokens"],
        "compact_output_tokens": compact_tokens,
        "compact_calls": len(compact_numbers),
        "unreturned_requests": len(kinds) - len(responses),
        "phase1_l4_s": row["phase1_l4_virtual_s"],
        "usage_complete": row["l4_clock_complete"],
        "patch": patch,
        "actions": actions,
    }


def audit_run(run: Path) -> dict[str, Any]:
    cases = [audit_case(p.parent) for p in sorted((run / "artifacts").glob("*/observation.json"))]
    groups = {}
    for outcome in sorted({c["outcome"] for c in cases}):
        selected = [c for c in cases if c["outcome"] == outcome]
        groups[outcome] = {
            "n": len(selected),
            "signals": dict(Counter(s for c in selected for s in c["signals"])),
            "tool_categories": dict(
                sum((Counter(c["tool_categories"]) for c in selected), Counter())
            ),
            "tool_errors": dict(sum((Counter(c["tool_errors"]) for c in selected), Counter())),
            "mean_tool_wall_s": statistics.mean(c["tool_wall_s"] for c in selected),
            "post_submit_actions": sum(c["post_submit_actions"] for c in selected),
            "full_reads": sum(c["full_reads"] for c in selected),
            "compact_output_tokens": sum(c["compact_output_tokens"] for c in selected),
        }
    return {
        "run": run.name,
        "run_json_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
        "method": json.loads((run / "run.json").read_text())["method"],
        "n": len(cases),
        "groups": groups,
        "cases": cases,
        "limitations": "Signals are observational, not causal labels. Verification errors need source/trace inspection. Scratch edits count as first edits; scaffolding is included in raw patches. All tasks retain their original outcomes.",
    }
