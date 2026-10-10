import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.traces.verify import HISTORY_CHECK

SKIPPED_SETUP = (
    "setup_container_wheels",
    "install_editable_package",
    "install_test_dependencies",
    "setup_workspace_test_config",
)


class EnvironmentSetupError(RuntimeError):
    """The task image cannot provide a clean /workspace repository."""


def relocate_command(repo_dir: str) -> str:
    quoted = shlex.quote(repo_dir)
    return " && ".join(
        [
            "cd /",
            "rm -rf /workspace",
            f"mv {quoted} /workspace",
            f"ln -s /workspace {quoted}",
            "git config --global --add safe.directory '*'",
            "git config --global user.email swegemma@localhost",
            "git config --global user.name swegemma",
        ]
    )


def _skip(*args: Any, **kwargs: Any) -> None:
    return None


def task_extract_snapshot(repo_dir: str) -> Callable[..., None]:
    def extract(
        docker: Any,
        container_id: str,
        snapshot_path: Path,
        *,
        patch_path: Path | None = None,
        base_snapshot_path: Path | None = None,
    ) -> None:
        moved = docker.exec(container_id, relocate_command(repo_dir))
        if moved.exit_code != 0:
            raise EnvironmentSetupError("Repository relocation failed: " + str(moved.stderr))
        history = docker.exec(container_id, "cd /workspace && " + HISTORY_CHECK)
        if history.exit_code != 0:
            raise EnvironmentSetupError("Commits after the base commit are present")

    return extract


def install_task_setup(repo_dir: str, runner_module: Any = None) -> None:
    """Point swegemma's container-A setup at the repository prebuilt in the task image."""
    if runner_module is None:
        from swegemma.harness import agent_runner  # ty: ignore[unresolved-import]

        runner_module = agent_runner
    for name in SKIPPED_SETUP:
        setattr(runner_module, name, _skip)
    runner_module.extract_snapshot = task_extract_snapshot(repo_dir)
