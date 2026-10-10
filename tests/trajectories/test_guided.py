import json
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig, CompactPlan, digest, write_json
from gemma4_agent.trajectories.guided import (
    action_catalog,
    check_guided_grounding,
    expand_plan,
    guided_request,
    source_ranges,
    validate_guided_plan,
)
from gemma4_agent.trajectories.report import collection_report


@pytest.fixture
def reference_patch() -> str:
    return "--- a/source.py\n+++ b/source.py\n@@ -1,2 +1,2 @@\n-answer = 0\n+answer = 42\n suffix = 1\n"


@pytest.fixture
def plan() -> dict[str, Any]:
    return {
        "steps": [
            {
                "analysis": "Inspect the implementation.",
                "tool_name": "read_file",
                "arguments": {"filepath": "source.py"},
            },
            {
                "analysis": "Correct the result.",
                "tool_name": "edit_file",
                "arguments": {
                    "filepath": "source.py",
                    "old_string": "answer = 0",
                    "new_string": "answer = 42",
                },
            },
            {
                "analysis": "Check patch formatting.",
                "tool_name": "run_command",
                "arguments": {"command": "git diff --check"},
            },
            {"analysis": "Submit the correction.", "tool_name": "submit_patch", "arguments": {}},
        ],
        "final": "Corrected the result.",
    }


def test_reference_plan_reads_before_edit(plan: dict[str, Any], reference_patch: str) -> None:
    validate_guided_plan(CompactPlan.model_validate(plan), reference_patch)
    plan["steps"].pop(0)
    with pytest.raises(ValueError, match="read before"):
        validate_guided_plan(CompactPlan.model_validate(plan), reference_patch)


@pytest.mark.parametrize(
    "text", ["Apply the reference patch.", "Use the gold solution.", "Hidden tests passed."]
)
def test_private_hindsight_cannot_be_student_intention(
    plan: dict[str, Any],
    reference_patch: str,
    text: str,
) -> None:
    plan["steps"][1]["analysis"] = text
    with pytest.raises(ValueError, match="privileged"):
        validate_guided_plan(CompactPlan.model_validate(plan), reference_patch)


@pytest.mark.parametrize(
    "command",
    [
        "git apply /tmp/fix.diff",
        'python -c \'open("source.py","w").write("42")\'',
        "pytest -q",
        "git diff --check; git apply x",
    ],
)
def test_reference_plan_cannot_bypass_real_edits(
    plan: dict[str, Any],
    reference_patch: str,
    command: str,
) -> None:
    plan["steps"][2]["arguments"]["command"] = command
    with pytest.raises(ValueError, match="optional"):
        validate_guided_plan(CompactPlan.model_validate(plan), reference_patch)


def test_plan_cannot_change_an_unrelated_path(plan: dict[str, Any], reference_patch: str) -> None:
    plan["steps"][1]["arguments"]["filepath"] = "tests/test_private.py"
    with pytest.raises(ValueError, match="production paths"):
        validate_guided_plan(CompactPlan.model_validate(plan), reference_patch)


def test_read_name_alone_does_not_ground_unseen_replacement(
    plan: dict[str, Any],
    reference_patch: str,
) -> None:
    ledger = [
        {"result": {"content": "unrelated code"}},
        *[{"result": {"status": "ok"}} for _ in range(3)],
    ]
    with pytest.raises(ValueError, match="complete old_string"):
        check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)
    ledger[0]["result"]["content"] = "answer = 0\nsuffix = 1\n"
    check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)


def test_existing_whole_file_write_requires_complete_actual_read(
    plan: dict[str, Any], reference_patch: str
) -> None:
    plan["steps"][1] = {
        "analysis": "Correct the implementation.",
        "tool_name": "write_file",
        "arguments": {"filepath": "source.py", "content": "answer = 42\nsuffix = 1\n"},
    }
    result = {"content": "answer = 0\n", "start_line": 1, "total_lines": 2, "is_truncated": True}
    ledger = [{"result": result}, {}, {}, {}]
    with pytest.raises(ValueError, match="complete untruncated"):
        check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)
    result.update(content="answer = 0\nsuffix = 1\n", is_truncated=False)
    check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)


def test_source_grounding_preserves_official_read_line_boundary_semantics(
    plan: dict[str, Any], reference_patch: str
) -> None:
    plan["steps"][1]["arguments"]["old_string"] = "answer = 0\nsuffix = 1\n"
    ledger = [
        {"result": {"content": "answer = 0\nsuffix = 1"}},
        *[{"result": {"status": "ok"}} for _ in range(3)],
    ]
    check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)
    plan["steps"].insert(
        1,
        {
            "analysis": "Read the remaining source line.",
            "tool_name": "read_file",
            "arguments": {"filepath": "source.py", "start_line": 2, "end_line": 2},
        },
    )
    ledger = [
        {"result": {"content": "answer = 0", "start_line": 1, "end_line": 1}},
        {"result": {"content": "suffix = 1", "start_line": 2, "end_line": 2}},
        *[{"result": {"status": "ok"}} for _ in range(3)],
    ]
    check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)
    ledger[1]["result"]["start_line"] = 3
    with pytest.raises(ValueError, match="complete old_string"):
        check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)


def test_sequential_edits_use_source_as_actually_updated(
    plan: dict[str, Any], reference_patch: str
) -> None:
    plan["steps"].insert(
        2,
        {
            "analysis": "Refine the answer.",
            "tool_name": "edit_file",
            "arguments": {
                "filepath": "source.py",
                "old_string": "answer = 42",
                "new_string": "answer = 43",
            },
        },
    )
    ledger = [
        {"result": {"content": "answer = 0\nsuffix = 1\n"}},
        *[{"result": {"status": "ok"}} for _ in range(4)],
    ]
    check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)
    plan["steps"][2]["arguments"]["old_string"] = "answer = 0"
    with pytest.raises(ValueError, match="complete old_string"):
        check_guided_grounding(CompactPlan.model_validate(plan), ledger, reference_patch)


def test_unobserved_test_success_is_not_a_student_target(
    plan: dict[str, Any],
    reference_patch: str,
) -> None:
    plan["final"] = "All tests pass."
    with pytest.raises(ValueError, match="privileged"):
        validate_guided_plan(CompactPlan.model_validate(plan), reference_patch)


def test_source_context_is_bounded_and_does_not_read_new_files() -> None:
    patch = "--- a/source.py\n+++ b/source.py\n@@ -200,250 +200,250 @@\n" + " unchanged\n" * 250
    ranges = source_ranges(patch)
    assert ranges[0]["start_line"] == 185
    assert ranges[-1]["end_line"] == 465
    assert all(row["end_line"] - row["start_line"] < 120 for row in ranges)
    assert source_ranges("--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+value = 42\n") == []


def test_catalog_preserves_literal_text_and_no_trailing_newline() -> None:
    patch = "--- a/source.py\n+++ b/source.py\n@@ -1 +1 @@\n-value = 0\n\\ No newline at end of file\n+value = 42\n\\ No newline at end of file\n"
    catalog = action_catalog(patch, [{"arguments": {"filepath": "source.py"}}])
    assert catalog[1]["arguments"]["old_string"] == "value = 0"
    assert catalog[1]["arguments"]["new_string"] == "value = 42"
    assert catalog[-1]["tool_name"] == "submit_patch"


@pytest.mark.parametrize(
    "corruption", [None, "missing_edit", "duplicate", "read_after_edit", "unknown"]
)
def test_teacher_selection_expands_exact_literals_or_rejects(
    reference_patch: str, corruption: str | None
) -> None:
    catalog = action_catalog(reference_patch, [{"arguments": {"filepath": "source.py"}}])
    request = [
        {"role": "user", "content": ""},
        {"role": "user", "content": json.dumps({"literal_action_catalog": catalog})},
    ]
    ids = ["read_0", "edit_1", "submit"]
    if corruption == "missing_edit":
        ids.pop(1)
    elif corruption == "duplicate":
        ids.insert(1, "read_0")
    elif corruption == "read_after_edit":
        ids[0], ids[1] = ids[1], ids[0]
    elif corruption == "unknown":
        ids[1] = "invented"
    content = json.dumps(
        {
            "steps": [
                {"action_id": identifier, "analysis": "Inspect or correct the answer."}
                for identifier in ids
            ],
            "final": "Corrected the answer.",
        }
    )
    if corruption is not None:
        with pytest.raises(ValueError, match=r"required|before"):
            expand_plan(content, request)
    else:
        plan = CompactPlan.model_validate_json(expand_plan(content, request))
        assert plan.steps[1].arguments == {
            "filepath": "source.py",
            "old_string": "answer = 0\nsuffix = 1\n",
            "new_string": "answer = 42\nsuffix = 1\n",
        }


def test_guidance_selects_only_issue_patch_and_real_source(reference_patch: str) -> None:
    config = CollectionConfig(
        docker_host="unix:///test.sock", gemma_tokenizer="local", mode="reference_guided"
    )
    task = {
        "problem_statement": "Correct the answer.",
        "test_patch": "WITHHELD",
        "FAIL_TO_PASS": ["PRIVATE"],
    }
    source = [{"arguments": {"filepath": "source.py"}, "result": {"content": "answer = 0"}}]
    messages = guided_request(
        task, reference_patch, source, [], "private teacher policy", config, ""
    )
    text = json.dumps(messages)
    assert "WITHHELD" not in text
    assert "PRIVATE" not in text
    payload = json.loads(messages[1]["content"])
    assert payload["reference_production_patch"] == reference_patch
    assert payload["base_source_observations"] == source
    assert config.planner_reasoning_effort == "low"
    retry = guided_request(
        task,
        reference_patch,
        source,
        [],
        "private teacher policy",
        config,
        "CommandError: git diff --check reports trailing whitespace",
    )
    actions = json.loads(retry[1]["content"])["literal_action_catalog"]
    assert "check" not in {action["action_id"] for action in actions}
    assert any(action["tool_name"] == "edit_file" for action in actions)


def test_reference_report_never_calls_gold_verification_blind_pass1(tmp_path: Path) -> None:
    config = CollectionConfig(
        tasks=2, docker_host="unix:///test.sock", gemma_tokenizer="local", mode="reference_guided"
    )
    write_json(tmp_path / "config.json", config.model_dump())
    tasks = [{"instance_id": name, "repo": "owner/repo"} for name in ("a", "b")]
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in tasks))
    (tmp_path / "evaluator").mkdir()
    (tmp_path / "evaluator/tasks.jsonl").write_text("{}\n")
    write_json(
        tmp_path / "manifest.json",
        {
            "config_sha256": digest(tmp_path / "config.json"),
            "tasks_sha256": digest(tmp_path / "tasks.jsonl"),
            "evaluator_tasks_sha256": digest(tmp_path / "evaluator/tasks.jsonl"),
            "n_families": 1,
            "bindings": {"a": {"license": "MIT"}, "b": {"license": "MIT"}},
        },
    )
    write_json(
        tmp_path / "artifacts/a/result.json",
        {
            "instance_id": "a",
            "accepted": False,
            "attempts": [{"verified": True, "compressions": [{"error": "public replay failure"}]}],
        },
    )
    report = collection_report(tmp_path)
    assert report["teacher_success_first_attempt"] is None
    assert report["teacher_success_any_attempt"] is None
    assert report["reference_verified_tasks"] == 1
    assert report["guided_plan_first_attempt_success"] == 0
    assert report["planned"] == 2
    assert report["pending"] == 1
