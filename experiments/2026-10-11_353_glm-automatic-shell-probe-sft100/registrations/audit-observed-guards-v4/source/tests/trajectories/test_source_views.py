from copy import deepcopy

import pytest

from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import CompactAction, ObservedActions, StudentLimits
from gemma4_agent.trajectories.evidence_compression import (
    check_causal_replay,
    essential_source_indices,
    evidence_request,
)
from gemma4_agent.trajectories.guided import check_guided_grounding
from gemma4_agent.trajectories.source_views import merge_observed_lines, shell_source_excerpt

PATCH = "--- a/core.py\n+++ b/core.py\n@@ -1,2 +1,2 @@\n-old\n+new\n suffix\n"


def shell(command: str, stdout: str = "old\nsuffix\n") -> dict:
    return {
        "tool": "run_command",
        "arguments": {"command": command},
        "result": {"status": "ok", "exit_code": 0, "stdout": stdout, "stderr": ""},
    }


@pytest.mark.parametrize(
    "command",
    [
        "cat core.py",
        "sed -n '1,2p' /workspace/core.py",
        "cd /workspace && head -n 2 ./core.py",
        "tail -n 2 core.py",
    ],
)
def test_literal_shell_reader_binds_actual_file_observation(command):
    excerpt = shell_source_excerpt(shell(command))
    assert excerpt is not None
    assert excerpt.path == "core.py"
    assert excerpt.content == "old\nsuffix"
    assert excerpt.start_line == (None if command.startswith("tail") else 1)


def test_marked_final_reader_separates_search_output():
    command = "grep -n old /workspace/other.py | head -20; echo \"=== source ===\"; sed -n '750,775p' /workspace/core.py"
    excerpt = shell_source_excerpt(shell(command, "other.py:2:old\n=== source ===\nold\nsuffix\n"))
    assert excerpt is not None
    assert excerpt.content == "old\nsuffix"
    assert excerpt.start_line == 750


@pytest.mark.parametrize(
    "command",
    [
        "echo old",
        "cat core.py other.py",
        "cat ../core.py",
        "cat /tmp/core.py",
        "cat .git/config",
        "cat *.py",
        "cd other && cat core.py",
        "echo MISSING_MARKER; cat core.py",
        "cat core.py | head -2",
        "cat core.py > out",
        "sed -n 2,1p core.py",
        "sed -n 0,2p core.py",
        'cat "$SOURCE"',
        "cat `echo core.py`",
        "cat core.py\necho old",
        "printf old; echo MARK; cat core.py",
    ],
)
def test_ambiguous_shell_output_is_never_edit_grounding(command):
    assert shell_source_excerpt(shell(command)) is None


@pytest.mark.parametrize("mutation", ["error", "nonzero", "empty", "repeated_marker"])
def test_unsuccessful_or_ambiguous_marker_read_is_not_evidence(mutation):
    row = shell("echo MARK; sed -n 1,2p core.py", "MARK\nold\nsuffix\n")
    if mutation == "error":
        row["result"]["status"] = "error"
    elif mutation == "nonzero":
        row["result"]["exit_code"] = 1
    elif mutation == "empty":
        row["result"]["stdout"] = ""
    else:
        row["result"]["stdout"] += "MARK\n"
    assert shell_source_excerpt(row) is None


def test_overlapping_and_adjacent_ranges_join_without_inventing_missing_lines():
    lines = {}
    assert merge_observed_lines(lines, "a\nb", 1) == ["a\nb"]
    assert merge_observed_lines(lines, "b\nc", 2) == ["a\nb\nc"]
    assert merge_observed_lines(lines, "e", 5) == ["a\nb\nc", "e"]
    assert merge_observed_lines(lines, "changed", 2) == ["changed"]


@pytest.fixture
def grounded() -> list[dict]:
    return [
        shell("sed -n '1,2p' /workspace/core.py"),
        {
            "tool": "edit_file",
            "arguments": {"filepath": "./core.py", "old_string": "old", "new_string": "new"},
            "result": {"status": "ok"},
        },
        shell("python -m pytest tests/test_core.py", "1 passed"),
        {"tool": "submit_patch", "arguments": {}, "result": {"status": "ok"}},
    ]


def plan(rows: list[dict]) -> ObservedActions:
    return ObservedActions(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in rows]
    )


def test_direct_source_navigation_preserves_literal_edits_and_real_checks(grounded):
    alignment = AlignmentDecision(
        decision="accept",
        reason="Issue identifies the public function",
        requirements=[],
        unrelated_changes=[],
        check_script="",
    )
    with pytest.raises(ValueError, match="localization"):
        check_causal_replay(plan(grounded), grounded, PATCH, alignment)
    check_causal_replay(plan(grounded), grounded, PATCH, alignment, require_localization=False)
    assert essential_source_indices(
        grounded, alignment, preserve_reads=True, require_localization=False
    ) == {0, 2}
    request = evidence_request(
        "Fix public behavior",
        {"executed_tools": grounded, "final_production_patch": PATCH},
        [],
        StudentLimits(),
        alignment,
        "policy",
        "",
        preserve_reads=True,
        require_localization=False,
    )
    import json

    payload = json.loads(request[1]["content"])
    assert payload["navigation_policy"] == "source_grounded"
    assert payload["source_edit_dependencies"][0]["candidate_prior_read_indices"] == [0]
    rows = grounded[1:]
    with pytest.raises(ValueError, match="complete old_string"):
        check_causal_replay(plan(rows), rows, PATCH, alignment, require_localization=False)


def test_shell_read_does_not_grant_whole_file_write_permission(grounded):
    rows = deepcopy(grounded)
    rows[1] = {
        "tool": "write_file",
        "arguments": {"filepath": "core.py", "content": "new\nsuffix\n"},
        "result": {"status": "ok"},
    }
    with pytest.raises(ValueError, match="complete untruncated"):
        check_guided_grounding(plan(rows), rows, PATCH)


def test_failed_read_cannot_supply_an_edit_anchor(grounded):
    rows = deepcopy(grounded)
    rows[0]["result"]["status"] = "error"
    with pytest.raises(ValueError, match="complete old_string"):
        check_guided_grounding(plan(rows), rows, PATCH)


def test_inconsistent_observed_ranges_cannot_retain_stale_edit_anchors(grounded):
    rows = deepcopy(grounded)
    rows.insert(1, shell("sed -n '1,2p' core.py", "changed\nsuffix\n"))
    with pytest.raises(ValueError, match="complete old_string"):
        check_guided_grounding(plan(rows), rows, PATCH)
