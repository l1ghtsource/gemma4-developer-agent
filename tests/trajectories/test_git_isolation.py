import subprocess
from pathlib import Path

import pytest

from gemma4_agent.trajectories.git_isolation import check_git_object_isolation
from gemma4_agent.trajectories.sandbox import CommandResult, NativeSandbox

BASE = "1" * 40
TREE = "2" * 40
BLOB = "3" * 40
EXTRA = "4" * 40
INVENTORY = f"commit {BASE}\ntree {TREE}\nblob {BLOB}\n"
REACHABLE = f"{BASE}\n{TREE}\n{BLOB}\n"


@pytest.mark.parametrize("width", [40, 64])
def test_complete_base_graph_accepts_sha1_and_sha256_metadata(width: int) -> None:
    base, tree = "a" * width, "b" * width
    check_git_object_isolation(base, f"tree {tree}\ncommit {base}\n", f"{base}\n{tree}\n")


@pytest.mark.parametrize(
    ("inventory", "reachable"),
    [
        (INVENTORY + f"commit {EXTRA}\n", REACHABLE),
        (INVENTORY + f"blob {EXTRA}\n", REACHABLE),
        (INVENTORY + f"tree {EXTRA}\n", REACHABLE),
        (INVENTORY + f"tag {EXTRA}\n", REACHABLE),
        (INVENTORY, REACHABLE + f"{EXTRA}\n"),
        (INVENTORY, f"{TREE}\n{BLOB}\n"),
        (f"tree {TREE}\nblob {BLOB}\n", REACHABLE),
        (INVENTORY + f"blob {BLOB}\n", REACHABLE),
        (INVENTORY, REACHABLE + f"{BLOB}\n"),
        (INVENTORY, f"{BASE}\n{TREE}\n{BLOB} filename.py\n"),
        (INVENTORY + "blob invalid\n", REACHABLE),
        (INVENTORY + f"unknown {EXTRA}\n", REACHABLE),
        ("", REACHABLE),
        (INVENTORY, ""),
    ],
)
def test_incomplete_or_additional_objects_cannot_pass(inventory: str, reachable: str) -> None:
    with pytest.raises(ValueError, match="Git object isolation"):
        check_git_object_isolation(BASE, inventory, reachable)


@pytest.fixture
def sandbox_start(monkeypatch: pytest.MonkeyPatch) -> tuple[NativeSandbox, list[str]]:
    sandbox = NativeSandbox("unix:///unused.sock", "git-object-fixture")
    actions: list[str] = []

    def docker(*args: str, timeout: float = 900) -> subprocess.CompletedProcess[str]:
        assert args[0] == "run"
        actions.append("run")
        return subprocess.CompletedProcess(args, 0, "container", "")

    def bootstrap(*args: object, **kwargs: object) -> CommandResult:
        return CommandResult(0, "", "")

    def copy(*args: object, **kwargs: object) -> None:
        actions.append("copy")

    def stop(name: str) -> None:
        sandbox.containers.remove(name)
        actions.append("stop")

    monkeypatch.setattr(sandbox, "docker", docker)
    monkeypatch.setattr(sandbox, "_exec", bootstrap)
    monkeypatch.setattr(sandbox, "copy_to", copy)
    monkeypatch.setattr(sandbox, "stop", stop)
    return sandbox, actions


@pytest.mark.parametrize("failure", [None, "orphan_blob", "orphan_commit", "git_error"])
def test_start_checks_objects_before_solver_access_and_cleans_failure(
    sandbox_start: tuple[NativeSandbox, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
) -> None:
    sandbox, actions = sandbox_start

    def execute(name: str, command: str) -> CommandResult:
        actions.append(command)
        if "rev-parse" in command:
            return CommandResult(0, f"{BASE}\n1\n", "")
        if "cat-file" in command:
            assert "protocol.allow=never" in command
            assert "GIT_NO_LAZY_FETCH=1" in command
            if failure == "git_error":
                return CommandResult(1, "", "metadata error")
            extra = f"{failure.removeprefix('orphan_')} {EXTRA}\n" if failure else ""
            return CommandResult(0, INVENTORY + extra, "")
        if "rev-list --objects" in command:
            assert "protocol.allow=never" in command
            assert "--no-replace-objects" in command
            return CommandResult(0, REACHABLE, "")
        assert command.startswith("git tag _swegemma_baseline")
        return CommandResult(0, "", "")

    monkeypatch.setattr(sandbox, "exec", execute)
    if failure:
        with pytest.raises(ValueError, match="Git object isolation"):
            sandbox.start("fixture", Path("unused.tgz"), BASE, "cpu-only")
        assert actions[-1] == "stop"
        assert not sandbox.containers
        assert not any(action.startswith("git tag") for action in actions)
    else:
        name = sandbox.start("fixture", Path("unused.tgz"), BASE, "cpu-only")
        assert name in sandbox.containers
        assert "stop" not in actions
        assert actions[-1].startswith("git tag")
