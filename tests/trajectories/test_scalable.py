import io
import json
import tarfile
from copy import deepcopy
from pathlib import Path

import pytest

from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.cohort import copy_frozen_originals
from gemma4_agent.trajectories.contracts import CompactAction, CompactPlan
from gemma4_agent.trajectories.eligibility import (
    EligibilityVerdict,
    SourceLines,
    eligibility_alignment,
    eligibility_request,
    parse_eligibility,
    quote_lines,
    validate_eligibility,
)
from gemma4_agent.trajectories.evidence_compression import (
    action_targets,
    behavior_check_observed,
    behavioral_test_failed,
    check_causal_replay,
    essential_source_indices,
    new_check_paths,
    observed_check_indices,
)
from gemma4_agent.trajectories.pipeline import selected_tasks

PATCH = "diff --git a/core.py b/core.py\n--- a/core.py\n+++ b/core.py\n@@ -1 +1 @@\n-old\n+new\n"
ISSUE = "The public function should return new."


def test_frozen_reuse_copies_judgment_and_original_but_no_old_compression(tmp_path: Path) -> None:
    parent, output = tmp_path / "parent", tmp_path / "derived"
    original = parent / "artifacts/task-1"
    (original / "judging").mkdir(parents=True)
    (original / "teacher-0/verification").mkdir(parents=True)
    (original / "teacher-0/compressed-0").mkdir()
    (parent / "tasks.jsonl").write_text('{"instance_id":"task-1"}\n')
    (parent / "status.json").write_text('{"planned":1,"completed":1}\n')
    (parent / "manifest.json").write_text('{"fixed":true}\n')
    (original / "result.json").write_text('{"accepted":true}\n')
    (original / "judging/result.json").write_text('{"accepted":true}\n')
    (original / "teacher-0/solve.json").write_text('{"submitted":true}\n')
    (original / "teacher-0/verification/result.json").write_text('{"passed":true}\n')
    (original / "teacher-0/compressed-0/plan.json").write_text('{"old":true}\n')
    (original / "teacher-0/compression-preflight.json").write_text('{"old":true}\n')
    registry = copy_frozen_originals(parent, output)
    assert registry["task_ids"] == ["task-1"]
    assert (output / "artifacts/task-1/teacher-0/solve.json").is_file()
    assert (output / "artifacts/task-1/judging/result.json").is_file()
    assert not (output / "artifacts/task-1/teacher-0/compressed-0").exists()
    assert not (output / "artifacts/task-1/teacher-0/compression-preflight.json").exists()
    assert len(registry["input_hashes"]) == 3
    with pytest.raises(ValueError, match="already registered"):
        copy_frozen_originals(parent, output)


def test_fixed_search_ids_run_in_source_order_and_reject_foreign_or_duplicate_ids() -> None:
    tasks = [{"instance_id": iid} for iid in ["a", "b", "c", "d"]]
    assert selected_tasks(tasks, ["d", "a"]) == [tasks[0], tasks[3]]
    for ids in [["a", "a"], ["a", "missing"]]:
        with pytest.raises(ValueError, match="unique members"):
            selected_tasks(tasks, ids)


@pytest.fixture
def verdict() -> EligibilityVerdict:
    return EligibilityVerdict(
        decision="accept",
        category="eligible",
        reason="Public return behavior is inferable",
        requirements=[
            {
                "identifier": "R1",
                "quote": "should return new",
                "meaning": "Correct public return value",
                "patch_paths": ["core.py"],
            }
        ],
        rejection_evidence=[],
        uncertainties=["A short inline reproducer is not yet available"],
    )


def test_eligibility_does_not_demand_a_judge_reproducer(verdict: EligibilityVerdict) -> None:
    validate_eligibility(verdict, ISSUE, PATCH)
    alignment = eligibility_alignment(verdict)
    assert alignment.check_script == ""
    assert alignment.requirements == verdict.requirements
    payload = json.loads(eligibility_request(ISSUE, PATCH, [], "policy")[1]["content"])
    assert "check_script" not in payload["output_schema"]["properties"]
    assert "test_patch" not in payload


def test_source_indices_resolve_exact_issue_text_without_model_copying(verdict) -> None:
    issue = "Bug report\r\n\r\nThe public function returns the wrong value.\nMore context."
    selection = verdict.model_dump()
    selection["requirements"][0].pop("quote")
    selection["requirements"][0]["issue_lines"] = {"first_line": 3, "last_line": 3}
    resolved, original = parse_eligibility(json.dumps(selection), issue, PATCH, "line_ranges")
    assert resolved.requirements[0].quote == "The public function returns the wrong value.\n"
    assert original == selection
    request = eligibility_request(issue, PATCH, [], "criteria", citations="line_ranges")
    payload = json.loads(request[1]["content"])
    assert payload["original_issue"] == issue
    assert payload["source_lines"]["original_issue"][2] == {
        "line": 3,
        "text": "The public function returns the wrong value.\n",
    }
    assert "line_ranges" in request[0]["content"]


@pytest.mark.parametrize(("first", "last"), [(2, 1), (1, 10), (2, 2)])
def test_source_ranges_cannot_invent_or_select_empty_evidence(first, last):
    with pytest.raises(ValueError, match=r"range|empty"):
        quote_lines("Bug report\n\n", SourceLines(first_line=first, last_line=last))


def test_indexed_rejection_still_requires_both_actual_sources(verdict):
    selection = verdict.model_dump() | {
        "decision": "reject",
        "category": "unsupported_patch",
        "requirements": [],
        "rejection_evidence": [
            {
                "source": "original_issue",
                "source_lines": {"first_line": 1, "last_line": 1},
                "explanation": "The production change contradicts this requirement",
            }
        ],
    }
    with pytest.raises(ValueError, match="both issue and patch"):
        parse_eligibility(json.dumps(selection), ISSUE, PATCH, "line_ranges")
    selection["rejection_evidence"].append(
        {
            "source": "production_patch",
            "source_lines": {"first_line": 5, "last_line": 6},
            "explanation": "The actual patch removes the required behavior",
        }
    )
    resolved, _ = parse_eligibility(json.dumps(selection), ISSUE, PATCH, "line_ranges")
    assert resolved.rejection_evidence[1].quote == "-old\n+new\n"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("category", "unsupported_patch"),
        ("requirements", []),
        (
            "rejection_evidence",
            [
                {
                    "source": "original_issue",
                    "quote": "public function",
                    "explanation": "There is insufficient reproducer machinery",
                }
            ],
        ),
    ],
)
def test_eligibility_cannot_hide_exclusions_inside_acceptance(verdict, field, value) -> None:
    row = EligibilityVerdict.model_validate(verdict.model_dump() | {field: value})
    with pytest.raises(ValueError, match="Accepted task"):
        validate_eligibility(row, ISSUE, PATCH)


def test_rejection_requires_actual_issue_and_patch_evidence(verdict) -> None:
    row = verdict.model_copy(update={"decision": "reject", "category": "unsupported_patch"})
    with pytest.raises(ValueError, match="explicit"):
        validate_eligibility(row, ISSUE, PATCH)
    data = row.model_dump() | {
        "rejection_evidence": [
            {
                "source": "original_issue",
                "quote": "public function",
                "explanation": "Mismatch explanation",
            }
        ]
    }
    with pytest.raises(ValueError, match="both issue and patch"):
        validate_eligibility(EligibilityVerdict.model_validate(data), ISSUE, PATCH)
    data["rejection_evidence"].append(
        {
            "source": "production_patch",
            "quote": "invented change",
            "explanation": "Mismatch explanation",
        }
    )
    with pytest.raises(ValueError, match="absent"):
        validate_eligibility(EligibilityVerdict.model_validate(data), ISSUE, PATCH)


@pytest.mark.parametrize(
    ("command", "recognized"),
    [
        ("python -c 'import core; assert core.run() == 3'", True),
        ("python - <<'PY'\nimport core\nassert core.run() == 3\nPY", True),
        ("python - <<'PY'\nimport core\nprint(core.run())\nPY", False),
        ("echo \"python - <<'PY'\nassert True\nPY\"", False),
        ("echo \"python - <<'PY'\nassert True\nPY\n\"", False),
        ("cd /workspace && python -m pytest tests/test_core.py", True),
        ("cd /workspace && timeout 170 python -m pytest tests -q 2>&1 | tail -3", True),
        ("DJANGO_SETTINGS_MODULE=testapp.settings timeout 170 python -m pytest tests", True),
        ("env PYTHONPATH=/workspace timeout 60 python -c 'import core; assert core.run()'", True),
        ("echo timeout 170 python -m pytest tests", False),
        ("echo python -c 'assert True'", False),
        ("python -c 'import core; print(core.run())'", False),
        ("python -c 'import core'", False),
        ("echo pytest", False),
        ("python -c 'assert ('", False),
    ],
)
def test_actual_assertions_or_test_runners_are_required(command, recognized) -> None:
    row = {
        "tool": "run_command",
        "arguments": {"command": command},
        "result": {"status": "ok", "stdout": "", "exit_code": 0},
    }
    assert behavior_check_observed(row) is recognized


@pytest.mark.parametrize("failed", [True, False])
def test_wrapped_runner_retains_actual_failure_even_when_tail_masks_exit(failed) -> None:
    row = {
        "tool": "run_command",
        "arguments": {
            "command": "cd /workspace && timeout 170 python -m pytest tests -q 2>&1 | tail -3"
        },
        "result": {
            "status": "ok",
            "stdout": "1 failed, 56 passed" if failed else "56 passed, 12 deselected",
            "exit_code": 0,
        },
    }
    assert behavioral_test_failed(row) is failed


@pytest.fixture
def executed() -> list[dict]:
    rows = [
        ("run_command", {"command": "git grep -n old"}, {"stdout": "core.py:1:old"}),
        (
            "read_file",
            {"filepath": "core.py"},
            {
                "content": "old",
                "start_line": 1,
                "end_line": 1,
                "total_lines": 1,
                "is_truncated": False,
            },
        ),
        (
            "read_file",
            {"filepath": "caller.py"},
            {
                "content": "core.run()",
                "start_line": 1,
                "end_line": 1,
                "total_lines": 1,
                "is_truncated": False,
            },
        ),
        ("edit_file", {"filepath": "core.py", "old_string": "old", "new_string": "new"}, {}),
        ("run_command", {"command": "python -m pytest tests/test_core.py"}, {"stdout": "1 passed"}),
        ("submit_patch", {}, {}),
    ]
    return [
        {"tool": tool, "arguments": args, "result": {"status": "ok", "exit_code": 0} | result}
        for tool, args, result in rows
    ]


def plan_for(rows: list[dict]) -> CompactPlan:
    return CompactPlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in rows]
    )


def test_optional_baseline_preserves_source_caller_and_final_check(verdict, executed) -> None:
    alignment = eligibility_alignment(verdict)
    assert essential_source_indices(executed, alignment, preserve_reads=True) == {0, 1, 2, 4}
    check_causal_replay(plan_for(executed), executed, PATCH, alignment)


@pytest.mark.parametrize(
    "change", ["missing_source", "check_before_edit", "print_only", "masked_failure"]
)
def test_actions_only_still_rejects_hollow_or_broken_sequences(verdict, executed, change) -> None:
    rows = deepcopy(executed)
    if change == "missing_source":
        del rows[1]
    elif change == "check_before_edit":
        rows[3], rows[4] = rows[4], rows[3]
    elif change == "print_only":
        rows[4]["arguments"]["command"] = "python -c 'print(3)'"
    else:
        rows[4]["result"]["stdout"] = "1 failed, 2 passed"
    with pytest.raises(ValueError, match=r"(?:not visible|behavior check|before edit|unseen)"):
        check_causal_replay(plan_for(rows), rows, PATCH, eligibility_alignment(verdict))


def test_prose_is_removed_without_rewriting_actions_or_originals(executed) -> None:
    original = plan_for(executed)
    original.steps[0].analysis = "Future tests passed; a privately known class needs editing."
    original.final = "The entire suite passed."
    cleaned = action_targets(original)
    assert (
        original.steps[0].analysis == "Future tests passed; a privately known class needs editing."
    )
    assert original.final == "The entire suite passed."
    assert not cleaned.final
    assert all(not step.analysis for step in cleaned.steps)
    assert [(s.tool_name, s.arguments) for s in cleaned.steps] == [
        (s.tool_name, s.arguments) for s in original.steps
    ]


def test_nonempty_public_check_keeps_old_differential_gate(verdict, executed) -> None:
    data = eligibility_alignment(verdict).model_dump() | {
        "check_script": "import json; print('{}')"
    }
    with pytest.raises(ValueError, match="same behavior check"):
        check_causal_replay(
            plan_for(executed), executed, PATCH, AlignmentDecision.model_validate(data)
        )


def test_cosmetic_doc_edit_keeps_source_grounding_without_repeating_runtime_check(
    verdict, executed
) -> None:
    doc_patch = "diff --git a/docs/usage.rst b/docs/usage.rst\n--- a/docs/usage.rst\n+++ b/docs/usage.rst\n@@ -1 +1 @@\n-before\n+after\n"
    rows = deepcopy(executed)
    rows.insert(
        3,
        {
            "tool": "read_file",
            "arguments": {"filepath": "docs/usage.rst"},
            "result": {
                "status": "ok",
                "content": "before",
                "start_line": 1,
                "end_line": 1,
                "total_lines": 1,
                "is_truncated": False,
            },
        },
    )
    rows.insert(
        -1,
        {
            "tool": "edit_file",
            "arguments": {
                "filepath": "docs/usage.rst",
                "old_string": "before",
                "new_string": "after",
            },
            "result": {"status": "ok"},
        },
    )
    check_causal_replay(plan_for(rows), rows, PATCH + doc_patch, eligibility_alignment(verdict))
    del rows[3]
    with pytest.raises(ValueError, match=r"not visible|before edit"):
        check_causal_replay(plan_for(rows), rows, PATCH + doc_patch, eligibility_alignment(verdict))


@pytest.fixture
def base_snapshot(tmp_path):
    path = tmp_path / "base.tgz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ["core.py", "tests/test_existing.py"]:
            info = tarfile.TarInfo(name)
            content = b"# existing base source\n"
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
        alias = tarfile.TarInfo("alias")
        alias.type = tarfile.SYMTYPE
        alias.linkname = "tests"
        archive.addfile(alias)
    return path


def test_only_new_checks_and_temporary_python_files_receive_permissions(base_snapshot):
    paths = [
        "/tmp/probe.py",
        "tests/test_new.py",
        "tests/test_existing.py",
        "tests/conftest.py",
        "../test_escape.py",
        "alias/test_new.py",
        "setup.py",
    ]
    rows = [{"tool": "write_file", "arguments": {"filepath": p}} for p in paths]
    assert new_check_paths(base_snapshot, rows) == {"/tmp/probe.py", "tests/test_new.py"}


def test_new_check_creation_and_execution_are_real_retained_dependencies(
    verdict, executed, base_snapshot
):
    rows = deepcopy(executed)
    rows.insert(
        4,
        {
            "tool": "write_file",
            "arguments": {
                "filepath": "tests/test_new.py",
                "content": "import core\nassert core.run() == 'new'\n",
            },
            "result": {"status": "ok"},
        },
    )
    rows[5]["arguments"]["command"] = "python /workspace/tests/test_new.py"
    allowed = new_check_paths(base_snapshot, rows)
    assert observed_check_indices(rows) == {5}
    assert 5 in essential_source_indices(rows, eligibility_alignment(verdict), preserve_reads=True)
    check_causal_replay(
        plan_for(rows), rows, PATCH, eligibility_alignment(verdict), allowed_probes=allowed
    )
    with pytest.raises(ValueError, match="final production paths"):
        check_causal_replay(plan_for(rows), rows, PATCH, eligibility_alignment(verdict))
    del rows[4]
    with pytest.raises(ValueError, match="behavior check"):
        check_causal_replay(
            plan_for(rows), rows, PATCH, eligibility_alignment(verdict), allowed_probes=allowed
        )


def test_a_future_script_cannot_qualify_an_earlier_execution():
    rows = [
        {
            "tool": "run_command",
            "arguments": {"command": "python /tmp/probe.py"},
            "result": {"status": "ok"},
        },
        {
            "tool": "write_file",
            "arguments": {"filepath": "/tmp/probe.py", "content": "assert True"},
            "result": {"status": "ok"},
        },
    ]
    assert observed_check_indices(rows) == set()


def test_operational_judge_failures_are_not_reported_as_bad_tasks(tmp_path):
    from gemma4_agent.trajectories.contracts import write_json
    from gemma4_agent.trajectories.report import eligibility_funnel

    judgments = {
        "good": {"accepted": True},
        "parse_failed": {"accepted": False, "operational_judging_failure": True},
        "disclosed": {"accepted": False, "exclusion_category": "solution_disclosed"},
        "unrelated": {"accepted": False, "exclusion_category": "unsupported_patch"},
    }
    for iid, row in judgments.items():
        write_json(tmp_path / "artifacts" / iid / "judging/result.json", row)
    tasks = [{"instance_id": iid} for iid in [*judgments, "waiting"]]
    assert eligibility_funnel(tmp_path, tasks) == {
        "eligible": 1,
        "operational_judging_failure": 1,
        "excluded_solution_disclosed": 1,
        "excluded_unsupported_patch": 1,
        "pending": 1,
    }
    write_json(tmp_path / "artifacts/good/result.json", {"judging": {"result_sha256": "changed"}})
    with pytest.raises(ValueError, match="differs from its checkpoint"):
        eligibility_funnel(tmp_path, tasks)


@pytest.mark.parametrize(
    ("read_path", "edit_path"),
    [
        ("core.py", "/workspace/core.py"),
        ("/workspace/core.py", "core.py"),
        ("/workspace/core.py", "/workspace/core.py"),
        ("./core.py", "/workspace//core.py"),
    ],
)
def test_equivalent_workspace_paths_keep_real_source_visibility(
    verdict, executed, read_path, edit_path
):
    rows = deepcopy(executed)
    for row in rows:
        if row["tool"] == "read_file" and row["arguments"].get("filepath") == "core.py":
            row["arguments"]["filepath"] = read_path
        elif row["tool"] == "edit_file" and row["arguments"].get("filepath") == "core.py":
            row["arguments"]["filepath"] = edit_path
    original = deepcopy(rows)
    plan = plan_for(rows)
    check_causal_replay(plan, rows, PATCH, eligibility_alignment(verdict))
    assert rows == original
    assert any(step.arguments.get("filepath") == edit_path for step in plan.steps)


@pytest.mark.parametrize("path", ["/workspace-other/core.py", "../core.py", "/tmp/core.py"])
def test_path_matching_cannot_grant_scope_outside_the_workspace(verdict, executed, path):
    rows = deepcopy(executed)
    for row in rows:
        if row["tool"] == "edit_file":
            row["arguments"]["filepath"] = path
    with pytest.raises(ValueError, match="final production paths"):
        check_causal_replay(plan_for(rows), rows, PATCH, eligibility_alignment(verdict))
