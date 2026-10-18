import json
from pathlib import Path

from gemma4_agent.evaluation.review_probe import tool_messages
from gemma4_agent.harnesses.candidates import BASIC_TOOLS
from scripts.runtime.research_state import write_json


def validate_staged_source_work(case: Path, family: str, mode: str) -> None:
    """Require actual source work in the declared sequential expert/review role."""
    requests = [
        json.loads(line) for line in (case / "http_requests.jsonl").read_text().splitlines()
    ]
    responses = {
        row["request_number"]: row
        for line in (case / "http_responses.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    role = "review_patch" if family == "review" else "source_expert"
    selected = [
        row for row in requests if row["request_kind"] == "agent" and row["sampling_role"] == role
    ]
    expected = (
        {"read_file", "get_status"}
        if family == "review"
        else (
            {"run_command", "read_file", "get_status"}
            if mode == "analyze"
            else set(BASIC_TOOLS[:-1])
        )
    )
    errors = []
    if not selected:
        errors.append("Declared sequential role made no actual model request")
    observed_source = False
    for row in selected:
        schema = {tool.get("function", {}).get("name") for tool in row["request"].get("tools", [])}
        if schema != expected:
            errors.append("Sequential role schemas differ from the declared tools")
        for message in tool_messages(row["request"], "read_file"):
            content = str(message.get("content", ""))
            observed_source |= (
                "def answer(value=2)" in content if family == "review" else "def answer(" in content
            )
        response = responses.get(row["request_number"], {})
        if response.get("status") != 200 or not response.get("usage"):
            errors.append("Sequential role response has incomplete provider usage")
    if not observed_source:
        errors.append("Sequential role did not observe the actual fixture source")
    write_json(
        case / "staged_source_integrity.json",
        {
            "family": family,
            "mode": mode,
            "model_calls": len(selected),
            "source_observed": observed_source,
            "errors": errors,
            "passed": not errors,
            "limitation": "Technical fixture. Stage report delivery, overall resolution, effective issue context and complete shared clock are validated separately.",
        },
    )
    if errors:
        raise ValueError("Staged source compatibility failed: " + "; ".join(errors))


def validate_expert_probe(case: Path, mode: str) -> None:
    """Require real fresh-context expert source work, return delivery and provider usage."""
    if mode not in {"analyze", "repair"}:
        raise ValueError("Unknown adaptive expert mode")
    requests = [
        json.loads(line) for line in (case / "http_requests.jsonl").read_text().splitlines()
    ]
    responses = {
        row["request_number"]: row
        for line in (case / "http_responses.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    expert = [row for row in requests if row["sampling_role"] == "source_expert"]
    expected = {"read_file", "get_status"} if mode == "analyze" else set(BASIC_TOOLS[:-1])
    errors = []
    if not expert:
        errors.append("Expert made no actual model request")
    source_observed = False
    mutation_observed = False
    for row in expert:
        schemas = {tool.get("function", {}).get("name") for tool in row["request"].get("tools", [])}
        if schemas != expected:
            errors.append("Expert tools differ from the declared mode")
        for message in tool_messages(row["request"], "read_file"):
            source_observed |= "def answer(" in str(message.get("content", ""))
        for name in ("edit_file", "write_file", "run_command"):
            mutation_observed |= bool(tool_messages(row["request"], name))
        response = responses.get(row["request_number"], {})
        if response.get("status") != 200 or not response.get("usage"):
            errors.append("Expert response has no complete provider usage")
    if not source_observed:
        errors.append("Expert did not observe the actual public-default source")
    if mode == "repair" and not mutation_observed:
        errors.append("Repair expert did not execute an implementation action")
    calls = {
        call.get("id")
        for row in requests
        if row["sampling_role"] == "main"
        for message in row["request"]["messages"]
        for call in message.get("tool_calls", [])
        if call.get("function", {}).get("name") == "source_expert"
    }
    if len(calls) != 1 or None in calls:
        errors.append("Root did not invoke exactly one expert")
    marker = "PLAN" if mode == "analyze" else "APPLIED"
    delivered = any(
        marker in str(message.get("content", ""))
        for row in requests
        if row["sampling_role"] == "main"
        for message in tool_messages(row["request"], "source_expert")
    )
    if not delivered:
        errors.append("Completed expert result was not delivered to the root")
    write_json(
        case / "expert_integrity.json",
        {
            "mode": mode,
            "expert_model_calls": len(expert),
            "expert_invocations": len(calls),
            "source_observed": source_observed,
            "implementation_action_observed": mutation_observed,
            "result_delivered": delivered,
            "errors": errors,
            "passed": not errors,
            "limitation": "Technical fixture only. Overall fixture resolution and complete shared usage are checked separately. Delegation triggers and action bounds are guidance.",
        },
    )
    if errors:
        raise ValueError("Adaptive expert compatibility failed: " + "; ".join(errors))
