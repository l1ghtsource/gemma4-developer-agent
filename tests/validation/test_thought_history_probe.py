import json
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.evaluation.thought_history_probe import validate_thought_history


@pytest.fixture
def history_case(tmp_path: Path) -> Path:
    requests = []
    for number in (1, 2):
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Complete the public source repair."}
        ]
        if number == 2:
            messages += [
                {"role": "assistant", "tool_calls": [{"id": "source-read"}]},
                {"role": "tool", "tool_call_id": "source-read", "content": "def answer(value=2)"},
            ]
        requests.append(
            {
                "request_number": number,
                "request_kind": "agent",
                "request": {
                    "messages": messages,
                    "chat_template_kwargs": {"enable_thinking": True},
                    "thinking_token_budget": 4096,
                },
            }
        )
    responses = [
        {
            "request_number": 1,
            "status": 200,
            "error": None,
            "choices": [
                {
                    "message": {
                        "reasoning": "Read the exact public definition before editing.",
                        "tool_calls": [{"id": "source-read"}],
                    }
                }
            ],
            "usage": {"completion_tokens": 100},
        },
        {
            "request_number": 2,
            "status": 200,
            "error": None,
            "choices": [{"message": {"content": "Visible source fix completed."}}],
            "usage": {"completion_tokens": 20},
        },
    ]
    for name, rows in [("http_requests.jsonl", requests), ("http_responses.jsonl", responses)]:
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "l4_clock.json").write_text(
        json.dumps({"complete": True, "calls": [{"output_tokens": 100}, {"output_tokens": 20}]})
    )
    (tmp_path / "observation.json").write_text(
        json.dumps({"l4_clock_complete": True, "output_tokens": 120})
    )
    traces = tmp_path / "evaluator/traces"
    traces.mkdir(parents=True)
    (traces / "trace_fixture.json").write_text(
        json.dumps({"steps": [{"source": "agent", "extra": {"event_type": "final"}}]})
    )
    return tmp_path


def test_gate_requires_reasoning_history_omission_and_full_generated_cost(
    history_case: Path,
) -> None:
    validate_thought_history(history_case, 4096)
    proof = json.loads((history_case / "thought_history_integrity.json").read_text())
    assert proof["passed"]
    assert proof["history_exercised_reasoning_requests"] == [1]
    assert proof["retained_tool_result_ids"] == ["source-read"]
    assert proof["http_output_tokens"] == proof["clock_output_tokens"] == 120


@pytest.mark.parametrize(
    "defect",
    [
        "disabled",
        "budget",
        "exposed",
        "trace_thought",
        "no_reasoning",
        "late_reasoning",
        "tool_result_missing",
        "missing_response",
        "unknown_usage",
        "visible_only_cost",
        "clock_incomplete",
        "duplicate_response",
    ],
)
def test_successful_behavior_cannot_bypass_thought_history_or_cost_gates(
    history_case: Path, defect: str
) -> None:
    request_path, response_path = (
        history_case / "http_requests.jsonl",
        history_case / "http_responses.jsonl",
    )
    requests = [json.loads(s) for s in request_path.read_text().splitlines()]
    responses = [json.loads(s) for s in response_path.read_text().splitlines()]
    if defect == "disabled":
        requests[0]["request"]["chat_template_kwargs"]["enable_thinking"] = False
    elif defect == "budget":
        requests[1]["request"]["thinking_token_budget"] = 128
    elif defect == "exposed":
        requests[1]["request"]["messages"][1]["reasoning_content"] = "Prior thought"
    elif defect == "trace_thought":
        (history_case / "evaluator/traces/trace_fixture.json").write_text(
            json.dumps({"steps": [{"extra": {"event_type": "thinking"}}]})
        )
    elif defect in {"no_reasoning", "late_reasoning"}:
        thought = responses[0]["choices"][0]["message"].pop("reasoning")
        if defect == "late_reasoning":
            responses[1]["choices"][0]["message"]["reasoning"] = thought
    elif defect == "tool_result_missing":
        requests[1]["request"]["messages"].pop()
    elif defect == "missing_response":
        responses.pop()
    elif defect == "unknown_usage":
        responses[0]["usage"] = None
    elif defect == "visible_only_cost":
        (history_case / "l4_clock.json").write_text(
            json.dumps({"complete": True, "calls": [{"output_tokens": 4}, {"output_tokens": 20}]})
        )
        (history_case / "observation.json").write_text(
            json.dumps({"l4_clock_complete": True, "output_tokens": 24})
        )
    elif defect == "clock_incomplete":
        (history_case / "l4_clock.json").write_text(json.dumps({"complete": False, "calls": []}))
    else:
        responses[1]["request_number"] = 1
    for path, rows in [(request_path, requests), (response_path, responses)]:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Thought history compatibility failed"):
        validate_thought_history(history_case, 4096)
    assert not json.loads((history_case / "thought_history_integrity.json").read_text())["passed"]
