import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.expert_probe import validate_expert_probe, validate_staged_source_work
from gemma4_agent.harnesses.candidates import BASIC_TOOLS


@pytest.mark.parametrize(
    ("family", "mode"), [("review", "required"), ("expert", "analyze"), ("expert", "repair")]
)
@pytest.mark.parametrize("defect", [None, "no_source", "no_usage", "wrong_role"])
def test_staged_source_gate_requires_actual_role_source_and_usage(
    tmp_path: Path, family: str, mode: str, defect: str | None
) -> None:
    tools = (
        ["read_file", "get_status"]
        if family == "review"
        else (["run_command", "read_file", "get_status"] if mode == "analyze" else BASIC_TOOLS[:-1])
    )
    row = {
        "request_number": 1,
        "request_kind": "agent",
        "sampling_role": "review_patch" if family == "review" else "source_expert",
        "request": {
            "tools": [{"function": {"name": name}} for name in tools],
            "messages": [
                {
                    "role": "tool",
                    "name": "read_file",
                    "content": "def answer(value=2):\n    return value",
                }
            ],
        },
    }
    response = {"request_number": 1, "status": 200, "usage": {"completion_tokens": 4}}
    if defect == "no_source":
        row["request"]["messages"] = []
    elif defect == "no_usage":
        response["usage"] = None
    elif defect == "wrong_role":
        row["sampling_role"] = "main"
    (tmp_path / "http_requests.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "http_responses.jsonl").write_text(json.dumps(response) + "\n")
    if defect:
        with pytest.raises(ValueError, match="Staged source compatibility failed"):
            validate_staged_source_work(tmp_path, family, mode)
    else:
        validate_staged_source_work(tmp_path, family, mode)
        assert json.loads((tmp_path / "staged_source_integrity.json").read_text())["passed"]


@pytest.mark.parametrize("mode", ["analyze", "repair"])
@pytest.mark.parametrize(
    "defect",
    [None, "no_expert", "wrong_tools", "no_source", "no_usage", "no_return", "two_experts"],
)
def test_expert_gate_requires_source_work_usage_and_delivered_result(
    tmp_path: Path, mode: str, defect: str | None
) -> None:
    main = {
        "request_number": 1,
        "sampling_role": "main",
        "request": {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "expert-1", "function": {"name": "source_expert"}}],
                }
            ]
        },
    }
    expert = {
        "request_number": 2,
        "sampling_role": "source_expert",
        "request": {
            "tools": [
                {"function": {"name": name}}
                for name in (["read_file", "get_status"] if mode == "analyze" else BASIC_TOOLS[:-1])
            ],
            "messages": [
                {
                    "role": "tool",
                    "name": "read_file",
                    "content": "def answer(value=1):\n    return value",
                }
            ],
        },
    }
    if mode == "repair":
        expert["request"]["messages"].append(
            {"role": "tool", "name": "edit_file", "content": "Applied edit"}
        )
    returned = {
        "request_number": 3,
        "sampling_role": "main",
        "request": {
            "messages": [
                {
                    "role": "tool",
                    "name": "source_expert",
                    "content": "PLAN" if mode == "analyze" else "APPLIED",
                }
            ]
        },
    }
    rows = [main, expert, returned]
    responses: list[dict[str, object]] = [
        {"request_number": 2, "status": 200, "usage": {"completion_tokens": 12}}
    ]
    if defect == "no_expert":
        rows.remove(expert)
    elif defect == "wrong_tools":
        expert["request"]["tools"].append({"function": {"name": "submit_patch"}})
    elif defect == "no_source":
        expert["request"]["messages"] = []
    elif defect == "no_usage":
        responses[0]["usage"] = None
    elif defect == "no_return":
        returned["request"]["messages"] = []
    elif defect == "two_experts":
        main["request"]["messages"][0]["tool_calls"].append(
            {"id": "expert-2", "function": {"name": "source_expert"}}
        )
    for name, values in [("http_requests.jsonl", rows), ("http_responses.jsonl", responses)]:
        (tmp_path / name).write_text("".join(json.dumps(value) + "\n" for value in values))
    if defect:
        with pytest.raises(ValueError, match="Adaptive expert compatibility failed"):
            validate_expert_probe(tmp_path, mode)
    else:
        validate_expert_probe(tmp_path, mode)
        assert json.loads((tmp_path / "expert_integrity.json").read_text())["passed"]
