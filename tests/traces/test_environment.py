from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.traces.environment import (
    SKIPPED_SETUP,
    EnvironmentSetupError,
    install_task_setup,
    relocate_command,
)


class FakeDocker:
    def __init__(self, codes: list[int]) -> None:
        self.codes = codes
        self.commands: list[str] = []

    def exec(self, container_id: str, command: str, *, timeout: int | None = None) -> Any:
        self.commands.append(command)
        return SimpleNamespace(exit_code=self.codes.pop(0), stdout="", stderr="boom")


def patched_module() -> Any:
    module = SimpleNamespace(**{name: object() for name in (*SKIPPED_SETUP, "extract_snapshot")})
    install_task_setup("/wtforms", runner_module=module)
    return module


def test_relocation_moves_the_repository_to_workspace() -> None:
    command = relocate_command("/wtforms")
    assert "rm -rf /workspace" in command
    assert "mv /wtforms /workspace" in command
    assert "ln -s /workspace /wtforms" in command
    assert "user.email" in command


def test_install_replaces_setup_steps() -> None:
    module = patched_module()
    for name in SKIPPED_SETUP:
        assert getattr(module, name)("docker", "cid", repo="x") is None
    docker = FakeDocker([0, 0])
    module.extract_snapshot(
        docker, "cid", Path("ignored.tgz"), patch_path=None, base_snapshot_path=None
    )
    assert docker.commands[0] == relocate_command("/wtforms")
    assert "rev-list" in docker.commands[1]


@pytest.mark.parametrize(
    ("codes", "message"), [([1], "relocation"), ([0, 1], "after the base commit")]
)
def test_setup_failures_raise(codes: list[int], message: str) -> None:
    module = patched_module()
    with pytest.raises(EnvironmentSetupError, match=message):
        module.extract_snapshot(FakeDocker(codes), "cid", Path("ignored.tgz"))
