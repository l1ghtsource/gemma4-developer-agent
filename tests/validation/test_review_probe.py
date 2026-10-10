import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.review_probe import tool_messages, validate_review_probe


def test_tool_result_identity_uses_call_id_and_rejects_unrelated_unnamed_result() -> None:
    request = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "read-1", "function": {"name": "read_file"}}],
            },
            {"role": "tool", "tool_call_id": "read-1", "content": "Actual source"},
            {"role": "tool", "tool_call_id": "other", "content": "Unrelated"},
        ]
    }
    assert [row["content"] for row in tool_messages(request, "read_file")] == ["Actual source"]


@pytest.mark.parametrize(
    "defect",
    [None, "no_review", "mutation_tool", "no_source", "no_usage", "no_feedback", "two_reviews"],
)
def test_review_gate_requires_actual_source_observation_usage_and_return(
    tmp_path: Path, defect: str | None
) -> None:
    call = {"id": "review-1", "function": {"name": "review_patch", "arguments": "{}"}}
    main = {
        "request_number": 1,
        "sampling_role": "main",
        "request": {"messages": [{"role": "assistant", "tool_calls": [call]}]},
    }
    reviewer = {
        "request_number": 2,
        "sampling_role": "review_patch",
        "request": {
            "tools": [{"function": {"name": name}} for name in ["read_file", "get_status"]],
            "messages": [
                {
                    "role": "tool",
                    "name": "read_file",
                    "content": "def answer(value=2):\n    return value",
                }
            ],
        },
    }
    final = {
        "request_number": 3,
        "sampling_role": "main",
        "request": {
            "messages": [{"role": "tool", "name": "review_patch", "content": "NO_OBSERVED_DEFECT"}]
        },
    }
    rows = [main, reviewer, final]
    responses: list[dict[str, object]] = [
        {"request_number": 2, "status": 200, "usage": {"completion_tokens": 19}}
    ]
    if defect == "no_review":
        rows.remove(reviewer)
    elif defect == "mutation_tool":
        reviewer["request"]["tools"].append({"function": {"name": "edit_file"}})
    elif defect == "no_source":
        reviewer["request"]["messages"] = []
    elif defect == "no_usage":
        responses[0]["usage"] = None
    elif defect == "no_feedback":
        final["request"]["messages"] = []
    elif defect == "two_reviews":
        main["request"]["messages"][0]["tool_calls"].append(call | {"id": "review-2"})
    for name, values in [("http_requests.jsonl", rows), ("http_responses.jsonl", responses)]:
        (tmp_path / name).write_text("".join(json.dumps(value) + "\n" for value in values))
    if defect:
        with pytest.raises(ValueError, match="Independent review compatibility failed"):
            validate_review_probe(tmp_path)
    else:
        validate_review_probe(tmp_path)
        assert json.loads((tmp_path / "review_integrity.json").read_text())["passed"]
