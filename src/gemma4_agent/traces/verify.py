import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from unidiff import PatchSet
from unidiff.errors import UnidiffParseError

from gemma4_agent.traces.tasks import TaskRecord

PROTECTED_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pyproject.toml",
        "tox.ini",
        "setup.cfg",
        "sitecustomize.py",
        "usercustomize.py",
        "_swegemma_stubs.py",
    }
)
TEST_DIRECTORIES = frozenset({"tests", "test", "testing"})
STATUSES = ("PASSED", "FAILED", "SKIPPED", "ERROR", "XFAIL", "XPASS")
SUCCESS = frozenset({"PASSED", "XFAIL"})
HISTORY_CHECK = (
    "git config --global --add safe.directory '*' && "
    'test -z "$(git rev-list --all --not HEAD)" && '
    "! (git fsck --unreachable --no-reflogs 2>/dev/null | grep -q commit)"
)
SANDBOX_LIMITS = ("--network", "none", "--memory", "4g", "--cpus", "2")

Runner = Callable[..., Any]


def is_protected(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1] if parts else ""
    if name in PROTECTED_NAMES or name.endswith(".pth"):
        return True
    return name.endswith(".py") and (
        name.startswith("test_")
        or name.endswith("_test.py")
        or any(part in TEST_DIRECTORIES for part in parts[:-1])
    )


def filter_protected(patch: str) -> str:
    """Drop test and runner-configuration files, as swegemma does before verification."""
    if not patch.strip():
        return ""
    try:
        files = PatchSet(patch)
    except UnidiffParseError:
        return patch
    return "".join(str(item) for item in files if not is_protected(item.path))


def parse_log_pytest(log: str) -> dict[str, str]:
    """SWE-bench's parse_log_pytest: '<STATUS> <node id>' summary lines from `pytest -rA`."""
    statuses: dict[str, str] = {}
    for line in log.splitlines():
        if not line.startswith(STATUSES):
            continue
        fields = (line.replace(" - ", " ") if line.startswith("FAILED") else line).split()
        if len(fields) > 1:
            statuses[fields[1]] = fields[0]
    return statuses


def verification_script(task: TaskRecord) -> str:
    return "\n".join(
        [
            f"cd {shlex.quote(task.repo_dir)} || exit 92",
            "git config --global --add safe.directory '*'",
            "if [ -s /patches/agent.diff ]; then",
            "  git apply --whitespace=nowarn /patches/agent.diff"
            " || git apply --3way --whitespace=nowarn /patches/agent.diff"
            " || { echo APPLY_AGENT_FAILED; exit 90; }",
            "fi",
            "git apply --whitespace=nowarn /patches/test.diff || { echo APPLY_TEST_FAILED; exit 91; }",
            task.test_cmd,
        ]
    )


def docker_command(image: str, patch_dir: Path, script: str) -> list[str]:
    mount = f"{patch_dir.resolve()}:/patches:ro"
    return ["docker", "run", "--rm", *SANDBOX_LIMITS, "-v", mount, image, "/bin/bash", "-c", script]


@dataclass(frozen=True)
class Verification:
    resolved: bool
    exit_code: int
    failed_tests: tuple[str, ...]
    log_tail: str


def verify_patch(
    task: TaskRecord,
    agent_patch: str,
    workdir: Path,
    *,
    runner: Runner = subprocess.run,
    timeout: int = 600,
) -> Verification:
    """Apply the filtered agent patch and the hidden tests in a fresh task container."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "agent.diff").write_text(filter_protected(agent_patch))
    (workdir / "test.diff").write_text(task.test_patch)
    required = (*task.fail_to_pass, *task.pass_to_pass)
    command = docker_command(task.image_name, workdir, verification_script(task))
    try:
        completed = runner(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return Verification(False, 124, required, "verification timeout")
    log = completed.stdout + completed.stderr
    (workdir / "test.log").write_text(log)
    statuses = parse_log_pytest(log)
    failed = tuple(test for test in required if statuses.get(test) not in SUCCESS)
    return Verification(
        bool(task.fail_to_pass) and not failed, completed.returncode, failed, log[-4000:]
    )


@dataclass(frozen=True)
class Gate:
    passed: bool
    reason: str


def gate_task(task: TaskRecord, workdir: Path, *, runner: Runner = subprocess.run) -> Gate:
    """Reject tasks with future history, unstable gold results or a passing empty patch."""
    check = f"cd {shlex.quote(task.repo_dir)} && {HISTORY_CHECK}"
    command = ["docker", "run", "--rm", *SANDBOX_LIMITS, task.image_name, "/bin/bash", "-c", check]
    history = runner(command, capture_output=True, text=True, timeout=600, check=False)
    if history.returncode != 0:
        return Gate(False, "future_history")
    for attempt in (1, 2):
        gold = verify_patch(task, task.patch, workdir / f"gold-{attempt}", runner=runner)
        if not gold.resolved:
            return Gate(False, f"gold_failed_{attempt}")
    empty = verify_patch(task, "", workdir / "empty", runner=runner)
    if not set(task.fail_to_pass) & set(empty.failed_tests):
        return Gate(False, "empty_patch_resolves")
    return Gate(True, "ok")
