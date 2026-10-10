import json
from pathlib import Path
from typing import Any

from scripts.runtime.research_state import write_json


def tool_messages(request: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """Resolve tool results through call IDs when the provider omits result names."""
    calls = {
        call.get("id"): call.get("function", {}).get("name")
        for message in request["messages"]
        for call in message.get("tool_calls", [])
        if call.get("id")
    }
    return [
        message
        for message in request["messages"]
        if message["role"] == "tool"
        and (message.get("name") or calls.get(message.get("tool_call_id"))) == name
    ]


def validate_review_probe(case: Path) -> None:
    """Require actual read-only review, feedback delivery and provider usage in a fixture."""
    requests = [
        json.loads(line) for line in (case / "http_requests.jsonl").read_text().splitlines()
    ]
    responses = {
        row["request_number"]: row
        for line in (case / "http_responses.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    review = [row for row in requests if row["sampling_role"] == "review_patch"]
    errors = []
    if not review:
        errors.append("Reviewer made no actual model request")
    observed_source = False
    for row in review:
        schemas = {tool.get("function", {}).get("name") for tool in row["request"].get("tools", [])}
        if schemas != {"read_file", "get_status"}:
            errors.append("Reviewer tools are not exactly read-only source and budget tools")
        for message in tool_messages(row["request"], "read_file"):
            content = str(message.get("content", ""))
            observed_source |= (
                "def answer(value=2)" in content or "def answer(value = 2)" in content
            )
        response = responses.get(row["request_number"], {})
        if response.get("status") != 200 or not response.get("usage"):
            errors.append("Reviewer response has no complete provider usage")
    if not observed_source:
        errors.append("Reviewer did not observe the applied public-default source")
    review_calls = [
        call
        for row in requests
        if row["sampling_role"] == "main"
        for message in row["request"]["messages"]
        for call in message.get("tool_calls", [])
        if call.get("function", {}).get("name") == "review_patch"
    ]
    # The same call appears again in later history; count actual call IDs.
    call_ids = {call.get("id") for call in review_calls}
    if len(call_ids) != 1 or None in call_ids:
        errors.append("Repair agent did not invoke exactly one review")
    feedback = any(
        any(
            marker in str(message.get("content", ""))
            for marker in ("DEFECT", "NO_OBSERVED_DEFECT", "UNVERIFIED")
        )
        for row in requests
        if row["sampling_role"] == "main"
        for message in tool_messages(row["request"], "review_patch")
    )
    if not feedback:
        errors.append("Reviewer feedback was not delivered to the repair model")
    write_json(
        case / "review_integrity.json",
        {
            "review_model_calls": len(review),
            "review_invocations": len(call_ids),
            "applied_source_observed": observed_source,
            "feedback_delivered": feedback,
            "errors": errors,
            "passed": not errors,
            "limitation": "Technical fixture only; complete session usage is checked separately. Review count/source bounds are prompt guidance in research runs.",
        },
    )
    if errors:
        raise ValueError("Independent review compatibility failed: " + "; ".join(errors))
