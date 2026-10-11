import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories.agent import TOOLS, instrument_tools
from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import CompactAction, ObservedActions
from gemma4_agent.trajectories.evidence_compression import check_causal_replay
from gemma4_agent.trajectories.tool_guards import (
    check_guard_ledger,
    check_workspace_writes,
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
