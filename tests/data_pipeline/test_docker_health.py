import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from gemma4_agent.data_pipeline import docker_health
from gemma4_agent.data_pipeline.dependency_errors import docker_infrastructure_failure


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("docker: Error response from daemon: read-only file system", True),
        ("OCI runtime create failed: read-only file system", True),
        ("pip install: [Errno 28] No space left on device", True),
        ("OpenBLAS pthread_create failed", True),
        (
            "UserWarning: Could not create /usr/local/share/solara/cdn due to "
            "[Errno 30] Read-only file system. Automatically disable assets proxy.\n"
            "TypeError: Starlette.__init__() got an unexpected keyword argument 'on_startup'",
            False,
        ),
        (
            "Failed to fetch remote model cost map; falling back to local backup.\n"
            "ModuleNotFoundError: No module named 'project.new_api'",
            False,
        ),
        ("Test timed out waiting for an external service", False),
    ],
)
def test_offline_test_warnings_do_not_invalidate_shared_docker(text: str, expected: bool) -> None:
    assert docker_infrastructure_failure(RuntimeError(text)) == expected


def test_control_storage_prevents_claims_even_when_dataset_storage_has_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = []

    def usage(path: Path) -> SimpleNamespace:
        paths.append(path)
        return SimpleNamespace(free=4096)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("No Docker job should start while control storage is full")

    monkeypatch.setattr(docker_health.shutil, "disk_usage", usage)
    monkeypatch.setattr(docker_health.subprocess, "run", forbidden)
    health = docker_health.DockerRuntime("python@sha256:fixed", control_storage=Path("/var"))
    assert not health.healthy()
    assert paths == [Path("/var")]
    assert health.report()["queue_preserved"]
    assert "control storage" in health.report()["error"]


def test_shared_probe_waits_after_daemon_failure_then_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    commands = []
    healthy = [False]

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(
            command, 0 if healthy[0] else 125, "", "no space left on device"
        )

    monkeypatch.setattr(docker_health.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(docker_health.subprocess, "run", run)
    health = docker_health.DockerRuntime("python@sha256:fixed")
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert not any(pool.map(lambda _: health.healthy(), range(8)))
    assert len(commands) == 2
    healthy[0] = True
    now[0] += 61
    assert health.healthy()
    assert health.report()["error"] is None
    health.invalidate("New Docker runtime failure")
    assert not health.healthy()
    assert len(commands) == 4
    now[0] += 61
    assert health.healthy()


def test_timed_out_probe_cleans_only_its_named_container(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 20)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(docker_health.subprocess, "run", run)
    health = docker_health.DockerRuntime("python@sha256:fixed")
    assert not health.healthy()
    name = commands[0][commands[0].index("--name") + 1]
    assert name.startswith("gemma4-health-")
    assert commands[1] == ["docker", "rm", "--force", name]
    assert "--network=none" in commands[0]
