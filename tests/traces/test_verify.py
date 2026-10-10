import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.verify import (
    docker_command,
    filter_protected,
    gate_task,
    is_protected,
    parse_log_pytest,
    verification_script,
    verify_patch,
)

PASSING = "PASSED tests/test_fields.py::test_flags_none\nPASSED tests/test_fields.py::test_other\n"
FAILING = (
    "FAILED tests/test_fields.py::test_flags_none - AssertionError\n"
    "PASSED tests/test_fields.py::test_other\n"
)


class FakeRunner:
    def __init__(self, logs: dict[str, str], history_code: int = 0) -> None:
        self.logs = logs
        self.history_code = history_code
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if "rev-list" in command[-1]:
            return subprocess.CompletedProcess(command, self.history_code, "", "")
        if "docker" in command[0] and "kill" in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        mount = next((part for part in command if part.endswith(":/patches:ro")), None)
        if mount is None:
            return subprocess.CompletedProcess(command, 0, "", "")
        label = Path(mount.removesuffix(":/patches:ro")).name
        return subprocess.CompletedProcess(command, 0, self.logs[label], "")


@pytest.mark.parametrize(
    ("path", "protected"),
    [
        ("tests/test_fields.py", True),
        ("src/pkg/tests/helpers.py", True),
        ("pkg/core_test.py", True),
        ("pyproject.toml", True),
        ("conftest.py", True),
        ("site/extra.pth", True),
        ("wtforms/fields/core.py", False),
        ("docs/tests.rst", False),
    ],
)
def test_protected_paths(path: str, protected: bool) -> None:
    assert is_protected(path) is protected


def test_filter_protected_keeps_only_source_files() -> None:
    patch = (
        "diff --git a/wtforms/core.py b/wtforms/core.py\n--- a/wtforms/core.py\n"
        "+++ b/wtforms/core.py\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/tests/test_core.py b/tests/test_core.py\n--- a/tests/test_core.py\n"
        "+++ b/tests/test_core.py\n@@ -1 +1 @@\n-a\n+b\n"
    )
    kept = filter_protected(patch)
    assert "wtforms/core.py" in kept
    assert "tests/test_core.py" not in kept
    assert filter_protected("") == ""


def test_filter_protected_fails_closed_on_malformed_patch() -> None:
    malformed = (
        "diff --git a/conftest.py b/conftest.py\n--- a/conftest.py\n"
        "+++ b/conftest.py\n@@ -1,10 +1 @@\n-a\n"
    )
    assert filter_protected(malformed) == ""


def test_filter_protected_removes_renames() -> None:
    rename_patch = (
        "diff --git a/tests/helpers.py b/pkg/helpers.py\n"
        "similarity index 100%\n"
        "rename from tests/helpers.py\n"
        "rename to pkg/helpers.py\n"
    )
    result = filter_protected(rename_patch)
    assert result == ""


def test_parse_log_pytest_reads_summary_lines() -> None:
    log = "collected 2\n" + FAILING + "ERROR tests/x.py::test_e\nSKIPPED [1] tests/x.py:3: no\n"
    assert parse_log_pytest(log) == {
        "tests/test_fields.py::test_flags_none": "FAILED",
        "tests/test_fields.py::test_other": "PASSED",
        "tests/x.py::test_e": "ERROR",
        "[1]": "SKIPPED",
    }


def test_script_applies_patches_before_tests(make_task: Callable[..., TaskRecord]) -> None:
    script = verification_script(make_task())
    assert script.index("/patches/agent.diff") < script.index("/patches/test.diff")
    assert script.splitlines()[0] == "cd /wtforms || exit 92"
    assert "timeout -k 10 600" in script.splitlines()[-1]


def test_docker_command_matches_sandbox_limits(tmp_path: Path) -> None:
    command = docker_command("img", tmp_path, "true")
    assert command[:3] == ["docker", "run", "--rm"]
    assert "--network" in command
    assert "none" in command
    assert "--memory" in command
    assert "4g" in command
    assert "--cpus" in command
    assert "2" in command
    assert f"{tmp_path.resolve()}:/patches:ro" in command


def test_verify_patch_requires_every_listed_test(
    tmp_path: Path, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    passed = verify_patch(task, task.patch, tmp_path / "ok", runner=FakeRunner({"ok": PASSING}))
    failed = verify_patch(task, task.patch, tmp_path / "bad", runner=FakeRunner({"bad": FAILING}))
    assert passed.resolved
    assert not failed.resolved
    assert failed.failed_tests == ("tests/test_fields.py::test_flags_none",)
    assert (tmp_path / "ok" / "test.diff").read_text() == task.test_patch


def test_verify_patch_reports_timeouts(
    tmp_path: Path, make_task: Callable[..., TaskRecord]
) -> None:
    commands: list[list[str]] = []

    def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if "docker" in command[0] and "kill" not in command:
            raise subprocess.TimeoutExpired(command, 600)
        return subprocess.CompletedProcess(command, 0, "", "")

    result = verify_patch(make_task(), "", tmp_path / "t", runner=runner)
    assert (result.resolved, result.exit_code) == (False, 124)
    kill_cmds = [cmd for cmd in commands if "docker" in cmd[0] and "kill" in cmd]
    assert len(kill_cmds) == 1
    assert kill_cmds[0][1] == "kill"


def test_gate_accepts_a_healthy_task(tmp_path: Path, make_task: Callable[..., TaskRecord]) -> None:
    runner = FakeRunner({"gold-1": PASSING, "gold-2": PASSING, "empty": FAILING})
    gate = gate_task(make_task(), tmp_path, runner=runner)
    assert (gate.passed, gate.reason) == (True, "ok")


@pytest.mark.parametrize(
    ("logs", "history", "reason"),
    [
        ({"gold-1": PASSING, "gold-2": PASSING, "empty": FAILING}, 1, "future_history"),
        ({"gold-1": FAILING, "gold-2": PASSING, "empty": FAILING}, 0, "gold_failed_1"),
        ({"gold-1": PASSING, "gold-2": FAILING, "empty": FAILING}, 0, "gold_failed_2"),
        ({"gold-1": PASSING, "gold-2": PASSING, "empty": PASSING}, 0, "empty_patch_resolves"),
        ({"gold-1": PASSING, "gold-2": PASSING, "empty": ""}, 0, "empty_patch_unverifiable"),
    ],
)
def test_gate_rejections(
    tmp_path: Path,
    make_task: Callable[..., TaskRecord],
    logs: dict[str, str],
    history: int,
    reason: str,
) -> None:
    gate = gate_task(make_task(), tmp_path, runner=FakeRunner(logs, history))
    assert (gate.passed, gate.reason) == (False, reason)
