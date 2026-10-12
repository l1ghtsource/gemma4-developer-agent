import json
from pathlib import Path

from gemma4_agent.evaluation.failure_analysis import decode_observation
from scripts.runtime.research_state import write_json


def validate_contract_features(case: Path, features: list[str]) -> None:
    """Require actual packaged source/edit/probe/caller behavior before registration."""
    if not set(features) <= {"context", "edit", "probe", "callers"}:
        raise ValueError("Unknown contract feature compatibility requirement")
    trace = next((case / "evaluator/traces").glob("trace_*.json"))
    steps = json.loads(trace.read_text())["steps"]
    observed = dict.fromkeys(features, False)
    details = []
    caller_mismatch_seen = False
    actual = {}
    for step in steps:
        if not step.get("observation"):
            continue
        for call in step.get("tool_calls", []):
            if call["function_name"] == "run_skill_script":
                actual[call["tool_call_id"]] = (call["arguments"], step["observation"])
    for args, observation in actual.values():
        if args.get("skill_name") != "contract-tools":
            continue
        outer = decode_observation(observation.get("content", ""))
        stdout = outer.get("stdout", outer.get("details", {}).get("stdout", ""))
        payload = decode_observation(stdout)
        if outer.get("exit_code", outer.get("details", {}).get("exit_code", 0)) or not payload:
            continue
        script = args.get("file_path")
        if script == "scripts/context.py" and "context" in observed:
            observed["context"] |= (
                payload.get("path") == "fixture_value.py"
                and payload.get("definition", {}).get("name") == "answer"
                and "def answer(" in payload.get("definition_source", "")
            )
        if script == "scripts/edit.py" and "edit" in observed:
            observed["edit"] |= (
                payload.get("changed") is True and payload.get("path") == "fixture_value.py"
            )
        if script == "scripts/probe.py" and "probe" in observed:
            observed["probe"] |= (
                payload.get("status") == "observed_assertion_transition"
                and payload.get("base", {}).get("exception_type") == "AssertionError"
                and payload.get("patched", {}).get("exception_type") is None
                and not payload.get("changed_source_mutated_by_probe", True)
                and bool(payload.get("base", {}).get("loaded_changed_python"))
                and bool(payload.get("patched", {}).get("loaded_changed_python"))
            )
        if script == "scripts/callers.py" and "callers" in observed:
            changed_signature = any(
                change.get("path") == "fixture_value.py"
                and change.get("target") == "fixture_value.answer"
                and change.get("before") == "value, *, legacy=False"
                and change.get("after") == "value"
                for change in payload.get("signature_changes", [])
            )
            if (
                changed_signature
                and payload.get("status") == "static_call_mismatch_candidates"
                and any(
                    finding.get("path") == "fixture_caller.py"
                    and finding.get("target") == "fixture_value.answer"
                    and "unexpected keyword: legacy" in finding.get("errors", [])
                    for finding in payload.get("findings", [])
                )
            ):
                caller_mismatch_seen = True
            elif (
                caller_mismatch_seen
                and changed_signature
                and payload.get("status") == "inconclusive"
                and payload.get("total_findings") == 0
                and payload.get("findings") == []
                and payload.get("files_scanned", 0) >= 2
                and not payload.get("scan_truncated", True)
            ):
                observed["callers"] = True
        details.append({"script": script, "result": payload})
    errors = [
        "Declared feature did not execute successfully: " + f
        for f, ok in observed.items()
        if not ok
    ]
    write_json(
        case / "contract_feature_integrity.json",
        {
            "features": features,
            "observed": observed,
            "details": details,
            "errors": errors,
            "passed": not errors,
            "limitation": "Technical public-default or caller fixture, not quality evidence. Caller gates require an observed intermediate mismatch followed by a scanned report without that mismatch. Complete HTTP usage, sampling, full issue uniqueness, final resolution and public caller retention are checked separately.",
        },
    )
    if errors:
        raise ValueError("Contract feature compatibility failed: " + "; ".join(errors))
