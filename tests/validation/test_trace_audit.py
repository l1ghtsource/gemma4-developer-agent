import json

import pytest

from gemma4_agent.evaluation.trace_audit import (
    action_kind,
    actions_from_steps,
    error_kind,
    patch_features,
)


@pytest.mark.parametrize(
    ("tool", "args", "response", "expected"),
    [
        ("run_command", {"command": "grep 'x' a.py"}, {"exit_code": 1}, "search_miss"),
        (
            "run_command",
            {"command": "pytest"},
            {"exit_code": 1, "stdout": "FAILED test_a AssertionError"},
            "assertion",
        ),
        (
            "run_command",
            {},
            {"details": {"exit_code": 2, "stderr": "ERROR collecting test_a.py"}},
            "collection",
        ),
        ("edit_file", {}, {"status": "error", "message": "old_string not found"}, "edit_mismatch"),
        ("run_command", {}, {"exit_code": 0, "stdout": "SyntaxError is a class"}, None),
        (
            "run_skill_script",
            {},
            {"status": "success", "stdout": '{"exit_code": 1, "stderr": "AssertionError"}'},
            "assertion",
        ),
        (
            "run_skill_script",
            {},
            {"status": "error", "message": "Command timed out after 30s"},
            "timeout",
        ),
        (
            "run_skill_script",
            {},
            {"error": "Skill malformed_name not found.", "error_code": "SKILL_NOT_FOUND"},
            "skill_dispatch",
        ),
        (
            "run_skill_script",
            {},
            {"status": "success", "stdout": '{"changed": false, "matches": 0}'},
            "edit_mismatch",
        ),
        (
            "run_skill_script",
            {},
            {"status": "success", "stdout": '{"changed": false, "exact_matches": 0}'},
            "edit_mismatch",
        ),
        (
            "edit_file",
            {"new_string": "replacement`,old_string:"},
            {"error": "The following mandatory input parameters are not present: old_string"},
            "tool_schema",
        ),
        (
            "run_skill_script",
            {"file_path": "scripts/tools.py"},
            {"error": "Argument 'skill_name' is required.", "error_code": "INVALID_ARGUMENTS"},
            "tool_schema",
        ),
        (
            "run_command",
            {"command": "python repro.py"},
            {"exit_code": 1, "stderr": "TypeError: unexpected keyword argument 'new'"},
            "command_error",
        ),
        (
            "run_skill_script",
            {"args": ["open", "source.py", "20", "30"]},
            {"status": "error", "stderr": "Execution time budget exceeded."},
            "skill_task_deadline",
        ),
    ],
)
def test_different_nonzero_results_are_not_all_verification_failures(
    tool: str, args: dict, response: dict, expected: str | None
) -> None:
    assert error_kind(tool, args, response) == expected


@pytest.mark.parametrize(
    ("arguments", "kind"),
    [
        (["locate", "--help"], "search"),
        (['"edit"', "source.py", "old", "new"], "edit"),
        (["scratch", "repro.py", "assert True"], "scratch"),
        (["exec", "pytest tests/test_a.py"], "verify"),
        (["exec", "python -c \"p.write_text('new')\""], "edit"),
    ],
)
def test_guarded_skill_actions_preserve_their_observed_role(arguments: list, kind: str) -> None:
    assert action_kind("run_skill_script", {"args": arguments}) == kind


@pytest.mark.parametrize(
    ("action", "kind"),
    [
        ("replace", "edit"),
        ("create", "edit"),
        ("open", "read"),
        ("locate", "search"),
        ("review", "review"),
    ],
)
def test_guarded_shell_helpers_are_actions_not_tool_errors(action: str, kind: str) -> None:
    args = {"command": "python /tmp/gemma-tools.py " + action + " source.py"}
    assert action_kind("run_command", args) == kind
    assert error_kind("run_command", args, {"exit_code": 0}) is None


def test_later_observation_is_merged_without_double_counting_the_action() -> None:
    call = {
        "tool_call_id": "a",
        "function_name": "run_command",
        "arguments": {"command": "pytest"},
        "extra": {"timestamp": 10},
    }
    pending = {"tool_calls": [call]}
    completed = {
        "tool_calls": [call],
        "observation": {
            "content": json.dumps({"exit_code": 1, "stdout": "AssertionError"}),
            "extra": {"timestamp": 12},
        },
    }
    actions = actions_from_steps([pending, completed, pending])
    assert len(actions) == 1
    assert actions[0]["error_kind"] == "assertion"
    assert actions[0]["wall_s"] == 2


def test_test_conflicts_and_truncated_build_configuration_are_observed_separately() -> None:
    patch = (
        "diff --git a/pyproject.toml b/pyproject.toml\n--- a/pyproject.toml\n+++ b/pyproject.toml\n"
        + "-old\n" * 30
        + "+new\n"
    )
    patch += "diff --git a/tests/test_a.py b/tests/test_a.py\n+<<<<<<< ours\n"
    features = patch_features(patch)
    assert features["test_files"] == ["tests/test_a.py"]
    assert features["config_truncation"] == ["pyproject.toml"]
    assert features["conflict_markers"]
