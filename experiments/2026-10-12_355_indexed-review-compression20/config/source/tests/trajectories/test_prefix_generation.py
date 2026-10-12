import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.cohort import validate_policy
from gemma4_agent.trajectories.contracts import CollectionConfig, CompactAction, CompactPlan
from gemma4_agent.trajectories.prefix_generation import (
    annotated_messages,
    annotated_plan,
    audit_rationales,
    generate_rationales,
    rationale_request,
)
from gemma4_agent.trajectories.sandbox import execute_plan


@pytest.fixture
def replay() -> tuple[CompactPlan, list[dict[str, Any]]]:
    plan = CompactPlan(
        steps=[
            CompactAction(
                tool_name="read_file",
                arguments={"filepath": "core.py"},
                analysis="SELECTOR_FUTURE_FAILURE",
            ),
            CompactAction(tool_name="run_command", arguments={"command": "pytest tests"}),
        ],
        final="SELECTOR_FUTURE_FINAL",
    )
    ledger = [
        {
            "tool": "read_file",
            "arguments": {"filepath": "core.py"},
            "result": {"content": "observed source"},
            "private_reasoning": "PRIVATE_EXTRA",
        },
        {
            "tool": "run_command",
            "arguments": {"command": "pytest tests"},
            "result": {"stdout": "PENDING_TEST_FAILURE"},
        },
    ]
    return plan, ledger


@pytest.mark.parametrize("index", [0, 1])
def test_writer_never_receives_pending_result_or_selector_hindsight(
    replay: tuple[CompactPlan, list[dict[str, Any]]], index: int
) -> None:
    plan, ledger = replay
    request = rationale_request("original issue", ledger, plan, index, "write intention")
    text = json.dumps(request)
    assert "SELECTOR_FUTURE" not in text
    assert "PENDING_TEST_FAILURE" not in text
    assert "PRIVATE_EXTRA" not in text
    payload = json.loads(request[1]["content"])
    assert len(payload["prior_executed_actions_and_observations"]) == index
    assert "analysis" not in payload["pending_action"]


def test_final_writer_only_sees_completed_fresh_results(
    replay: tuple[CompactPlan, list[dict[str, Any]]],
) -> None:
    plan, ledger = replay
    request = rationale_request("original issue", ledger, plan, 2, "write summary")
    assert "PENDING_TEST_FAILURE" in json.dumps(request)
    assert "SELECTOR_FUTURE" not in json.dumps(request)
    assert json.loads(request[1]["content"])["pending_action"] == {"kind": "final_summary"}


def test_writer_refuses_observations_from_different_actions(
    replay: tuple[CompactPlan, list[dict[str, Any]]],
) -> None:
    plan, ledger = replay
    ledger[0]["arguments"]["filepath"] = "another.py"
    with pytest.raises(ValueError, match="differs from freshly"):
        rationale_request("original issue", ledger, plan, 1, "writer policy")


def test_reannotation_preserves_calls_observations_and_original_records(
    replay: tuple[CompactPlan, list[dict[str, Any]]],
) -> None:
    selected, ledger = replay
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "student policy"},
        {"role": "user", "content": "original issue"},
    ]
    functions = {row["tool"]: lambda result=row["result"], **_: deepcopy(result) for row in ledger}
    execute_plan(selected.steps, functions, messages)
    original = deepcopy(messages)
    annotations = [
        {"analysis": "Read the module."},
        {"analysis": "Run the tests to inspect their result."},
        {"final": "The tests reported a failure."},
    ]
    plan = annotated_plan(selected, annotations)
    result = annotated_messages(messages, plan)
    assert messages == original
    assert selected.steps[0].analysis == "SELECTOR_FUTURE_FAILURE"
    assert [m for m in result if m["role"] == "tool"] == [
        m for m in original if m["role"] == "tool"
    ]
    assert [m["tool_calls"] for m in result if m.get("tool_calls")] == [
        m["tool_calls"] for m in original if m.get("tool_calls")
    ]
    assert result[-1]["content"] == annotations[-1]["final"]
    plan.steps[0].arguments["filepath"] = "another.py"
    with pytest.raises(ValueError, match="cannot alter"):
        annotated_messages(messages, plan)


def test_generated_prose_is_bound_to_actual_prefix_requests_and_answers(
    replay: tuple[CompactPlan, list[dict[str, Any]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected, ledger = replay
    answers = [{"analysis": "Read source."}, {"analysis": "Run tests."}, {"final": "Tests failed."}]
    config = CollectionConfig(docker_host="test", gemma_tokenizer="test")
    journal_checks = []

    async def call(_: Any, directory: Path, request: list[dict[str, str]]) -> tuple[str, Any]:
        index = int(directory.name.split("-")[-1])
        directory.mkdir(parents=True)
        (directory / "effective_request.json").write_text(json.dumps(request))
        (directory / "usage.json").write_text('{"fixture":true}')
        text = json.dumps(answers[index])
        (directory / "answer.txt").write_text(text)
        return text, {"fixture": True}

    def check(directory: Path, _: Any) -> None:
        journal_checks.append(directory.name)

    monkeypatch.setattr("gemma4_agent.trajectories.provider.structured_call", call)
    monkeypatch.setattr("gemma4_agent.trajectories.audit.check_provider_lineage", check)
    generated = asyncio.run(
        generate_rationales(config, tmp_path, "original issue", ledger, selected, "writer policy")
    )
    assert (
        audit_rationales(tmp_path, "original issue", ledger, selected, "writer policy") == generated
    )
    assert journal_checks == ["step-0", "step-1", "step-2"]
    request_path = tmp_path / "step-0/effective_request.json"
    request = json.loads(request_path.read_text())
    payload = json.loads(request[1]["content"])
    payload["prior_executed_actions_and_observations"] = ledger
    request[1]["content"] = json.dumps(payload)
    request_path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="future evidence"):
        audit_rationales(tmp_path, "original issue", ledger, selected, "writer policy")


def test_prefix_mode_cannot_silently_change_version4_inputs(tmp_path: Path) -> None:
    config = CollectionConfig(
        mode="reference_rollout",
        rationale_mode="prefix_only",
        docker_host="test",
        gemma_tokenizer="test",
    )
    with pytest.raises(ValueError, match="requires version5"):
        validate_policy(config, tmp_path)
