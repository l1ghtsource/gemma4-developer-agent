import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories.agent import TOOLS, instrument_tools, student_budget_guidance
from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import CollectionConfig, CompactAction, ObservedActions
from gemma4_agent.trajectories.evidence_compression import check_causal_replay
from gemma4_agent.trajectories.tool_guards import (
    check_argument_guard_ledger,
    check_guard_ledger,
    check_workspace_writes,
    edit_anchor_observed,
    protected_write_path,
)


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_reader.py",
        "/workspace/tests/test_reader.py",
        "test_core.py",
        "conftest.py",
        "pyproject.toml",
        "requirements.txt",
        "uv.lock",
        "/tmp/check.py",
        "../tests/x.py",
    ],
)
def test_protected_paths_are_public_and_canonical(path: str) -> None:
    assert protected_write_path(path)


@pytest.mark.parametrize("path", ["core.py", "/workspace/src/reader/core.py", "CHANGES.rst"])
def test_production_and_document_paths_remain_editable(path: str) -> None:
    assert not protected_write_path(path)


def test_guard_refuses_write_counts_budget_and_records_real_policy_error(tmp_path: Path) -> None:
    state = SimpleNamespace(calls=0, writes=[])

    def budget() -> str | None:
        state.calls += 1
        return None

    def edit(filepath: str, old_string: str, new_string: str) -> dict:
        budget()
        state.writes.append(filepath)
        return {"status": "ok"}

    ctx = SimpleNamespace(
        check_budget=budget,
        create_tools=lambda: dict.fromkeys(TOOLS, edit),
    )
    tools = instrument_tools(ctx, tmp_path, guarded_file_tools=True)
    result = tools["edit_file"](
        filepath="tests/test_core.py", old_string="wrong", new_string="right"
    )
    assert result["error_type"] == "FileWriteProtected"
    assert state == SimpleNamespace(calls=1, writes=[])
    tools["edit_file"](filepath="core.py", old_string="wrong", new_string="right")
    assert state == SimpleNamespace(calls=2, writes=["core.py"])
    ledger = [json.loads(row) for row in (tmp_path / "tools.jsonl").read_text().splitlines()]
    check_guard_ledger(ledger)
    assert "Public write guard" in tools["edit_file"].__doc__
    ledger[0]["result"] = {"status": "ok"}
    with pytest.raises(ValueError, match="declared public guard"):
        check_guard_ledger(ledger)


def test_budget_error_takes_precedence_and_legacy_tools_are_unchanged(tmp_path: Path) -> None:
    writes = []

    def write(filepath: str, content: str) -> dict:
        writes.append(filepath)
        return {"status": "ok"}

    ctx = SimpleNamespace(
        check_budget=lambda: json.dumps({"status": "error", "error_type": "BudgetExceeded"}),
        create_tools=lambda: dict.fromkeys(TOOLS, write),
    )
    result = instrument_tools(ctx, tmp_path, guarded_file_tools=True)["write_file"](
        filepath="test_core.py", content="changed"
    )
    assert result["error_type"] == "BudgetExceeded"
    assert not writes
    instrument_tools(ctx, tmp_path)["write_file"](filepath="test_core.py", content="changed")
    assert writes == ["test_core.py"]


def test_argument_error_is_counted_observation_and_valid_retry_executes_once(tmp_path: Path):
    state = SimpleNamespace(calls=0, reads=[])

    def budget():
        state.calls += 1

    def read_file(filepath: str, start_line: int = 1):
        budget()
        state.reads.append((filepath, start_line))
        return {"status": "ok", "content": "real source"}

    ctx = SimpleNamespace(check_budget=budget, create_tools=lambda: dict.fromkeys(TOOLS, read_file))
    tools = instrument_tools(ctx, tmp_path, guarded_arguments=True)
    result = tools["read_file"](filepath="core.py", limit=100)
    assert result["error_type"] == "ArgumentsInvalid"
    assert "start_line" in result["error_message"]
    assert state == SimpleNamespace(calls=1, reads=[])
    assert tools["read_file"](filepath="core.py", start_line=2)["status"] == "ok"
    assert state == SimpleNamespace(calls=2, reads=[("core.py", 2)])
    ledger = list(map(json.loads, (tmp_path / "tools.jsonl").read_text().splitlines()))
    declarations = [
        {
            "function": {
                "name": "read_file",
                "parameters": {
                    "properties": {"filepath": {}, "start_line": {}},
                    "required": ["filepath"],
                },
            }
        }
    ]
    check_argument_guard_ledger(ledger, declarations)
    check_guard_ledger(ledger, argument_declarations=declarations)
    with pytest.raises(ValueError, match="actual public declarations"):
        check_guard_ledger(ledger)
    ledger[0]["arguments"].pop("limit")
    with pytest.raises(ValueError, match="actual public declaration"):
        check_argument_guard_ledger(ledger, declarations)


@pytest.mark.parametrize("args", [{"unexpected": 1}, {}])
def test_argument_guard_honors_budget_and_missing_required_args(tmp_path: Path, args: dict):
    calls = []

    def read_file(filepath: str):
        calls.append(filepath)
        raise AssertionError("Invalid action must not invoke tool")

    ctx = SimpleNamespace(
        check_budget=lambda: json.dumps({"status": "error", "error_type": "BudgetExceeded"}),
        create_tools=lambda: dict.fromkeys(TOOLS, read_file),
    )
    tools = instrument_tools(ctx, tmp_path, guarded_arguments=True)
    assert tools["read_file"](**args)["error_type"] == "BudgetExceeded"
    assert not calls
    with pytest.raises(TypeError):
        instrument_tools(ctx, tmp_path)["read_file"](**args)


def test_unfiltered_shell_test_mutation_is_rejected() -> None:
    patch = "diff --git a/tests/test_core.py b/tests/test_core.py\n--- a/tests/test_core.py\n+++ b/tests/test_core.py\n@@ -1 +1 @@\n-assert wrong\n+assert right\n"
    with pytest.raises(ValueError, match="PublicWriteViolation"):
        check_workspace_writes(patch)
    check_workspace_writes(patch.replace("tests/test_core.py", "src/core.py"))


def test_original_successful_test_edit_rejects_before_compression() -> None:
    ledger: list[dict[str, Any]] = [
        {
            "tool": "edit_file",
            "arguments": {"filepath": "tests/test_core.py"},
            "result": {"status": "ok"},
        }
    ]
    plan = ObservedActions(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
    )
    alignment = AlignmentDecision(
        decision="accept",
        reason="An observable issue",
        requirements=[],
        unrelated_changes=[],
        check_script="",
    )
    with pytest.raises(ValueError, match="declared public guard"):
        check_causal_replay(
            plan, ledger, "", alignment, require_localization=False, strict_writes=True
        )


def source_read(content: str, start: int = 1) -> dict[str, Any]:
    return {
        "tool": "read_file",
        "arguments": {"filepath": "/workspace/core.py"},
        "result": {"status": "ok", "content": content, "start_line": start},
    }


@pytest.mark.parametrize(("second_start", "expected"), [(2, True), (3, False)])
def test_anchor_requires_adjacent_real_read_lines(second_start: int, expected: bool) -> None:
    args = {"filepath": "core.py", "old_string": "first\nsecond\n"}
    assert (
        edit_anchor_observed(args, [source_read("first", 1), source_read("second", second_start)])
        is expected
    )


def test_anchor_uses_actual_edited_state_and_conflicting_reads_invalidate_old_source() -> None:
    rows = [
        source_read("old\nother"),
        {
            "tool": "edit_file",
            "arguments": {"filepath": "core.py", "old_string": "old", "new_string": "new"},
            "result": {"status": "ok"},
        },
    ]
    assert edit_anchor_observed({"filepath": "core.py", "old_string": "new"}, rows)
    assert not edit_anchor_observed({"filepath": "core.py", "old_string": "old"}, rows)
    rows.append(source_read("unexpected", 1))
    rows.append(source_read("different", 1))
    assert not edit_anchor_observed({"filepath": "core.py", "old_string": "unexpected"}, rows)


def test_actual_tool_guard_denies_unread_edit_then_recovers_after_real_read(tmp_path: Path) -> None:
    state = SimpleNamespace(calls=0, source="old", writes=[])

    def budget() -> None:
        state.calls += 1

    def read(filepath: str) -> dict:
        budget()
        return {"status": "ok", "content": state.source, "start_line": 1}

    def edit(filepath: str, old_string: str, new_string: str) -> dict:
        budget()
        state.writes.append(filepath)
        state.source = state.source.replace(old_string, new_string)
        return {"status": "ok"}

    ctx = SimpleNamespace(
        check_budget=budget,
        create_tools=lambda: dict.fromkeys(TOOLS, edit) | {"read_file": read},
    )
    tools = instrument_tools(ctx, tmp_path, guarded_file_tools=True, guarded_source_edits=True)
    args = {"filepath": "core.py", "old_string": "old", "new_string": "new"}
    assert tools["edit_file"](**args)["error_type"] == "SourceNotObserved"
    assert state.calls == 1
    assert state.source == "old"
    assert not state.writes
    tools["read_file"](filepath="core.py")
    assert tools["edit_file"](**args)["status"] == "ok"
    assert state.calls == 3
    assert state.source == "new"
    assert state.writes == ["core.py"]
    ledger = list(map(json.loads, (tmp_path / "tools.jsonl").read_text().splitlines()))
    check_guard_ledger(ledger, guarded_source_edits=True)
    assert ledger[0]["origin"] == "public_source_edit_guard"
    assert "Public source guard" in tools["edit_file"].__doc__
    ledger[0]["result"] = {"status": "ok"}
    with pytest.raises(ValueError, match="declared public source guard"):
        check_guard_ledger(ledger, guarded_source_edits=True)


def test_source_guard_requires_file_contract_and_preserves_budget_error(tmp_path: Path) -> None:
    def edit(filepath: str, old_string: str, new_string: str) -> dict:
        raise AssertionError("Underlying edit must not execute")

    ctx = SimpleNamespace(
        check_budget=lambda: json.dumps({"status": "error", "error_type": "TimeoutExceeded"}),
        create_tools=lambda: dict.fromkeys(TOOLS, edit),
    )
    with pytest.raises(ValueError, match="require the public"):
        instrument_tools(ctx, tmp_path, guarded_source_edits=True)
    tools = instrument_tools(ctx, tmp_path, guarded_file_tools=True, guarded_source_edits=True)
    assert (
        tools["edit_file"](filepath="core.py", old_string="old", new_string="new")["error_type"]
        == "TimeoutExceeded"
    )
    check_guard_ledger(
        list(map(json.loads, (tmp_path / "tools.jsonl").read_text().splitlines())),
        guarded_source_edits=True,
    )


def test_initial_student_guidance_exposes_real_limits_without_lowering_teacher_caps() -> None:
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    text = student_budget_guidance(config)
    assert '"sequence_tokens": 32768' in text
    assert '"generated_tokens": 8192' in text
    assert "26214" in text
    assert "not a teacher cutoff" in text
    assert config.teacher_tool_calls == 400
    assert config.teacher_seconds == 3600
