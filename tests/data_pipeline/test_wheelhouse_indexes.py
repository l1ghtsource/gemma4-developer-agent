import subprocess
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline import wheelhouse


@pytest.mark.parametrize("cpu", [False, True])
def test_cpu_index_can_fall_back_to_pypi_for_unavailable_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu: bool
) -> None:
    commands = []

    def resolve(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, "", "resolver stopped")

    monkeypatch.setattr(wheelhouse.subprocess, "run", resolve)
    requirements = ["setuptools==80.9.0", *(["torch==2.7.1"] if cpu else [])]
    with pytest.raises(RuntimeError, match="resolver stopped"):
        wheelhouse.prepare_wheelhouse(requirements, tmp_path, "http://localhost:1234")
    command = commands[0]
    assert command[command.index("--index-url") + 1] == "https://pypi.org/simple"
    if cpu:
        assert command[command.index("--index") + 1] == "https://download.pytorch.org/whl/cpu"
        assert command[command.index("--index-strategy") + 1] == "unsafe-first-match"
    else:
        assert "--index" not in command
