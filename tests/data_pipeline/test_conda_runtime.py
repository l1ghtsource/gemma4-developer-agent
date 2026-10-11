import subprocess
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline import conda_runtime


def test_conda_preparation_retains_successful_steps_and_frozen_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    fail = True

    def prepare(image: str, proxy: str, directory: Path, args: list[str], *, python: bool):
        assert python
        assert "CONDA_PKGS_DIRS" in args[1]
        calls.append(args[1])
        if "python=3.8" in args[1] and fail:
            return subprocess.CompletedProcess(args, 1, "", "download interrupted")
        if "runtime.tgz" in args[1]:
            (directory / "runtime.tgz").write_bytes(b"archive")
        return subprocess.CompletedProcess(args, 0, "prepared", "")

    monkeypatch.setattr(conda_runtime, "isolated_package_command", prepare)
    with pytest.raises(RuntimeError, match="python38"):
        conda_runtime.prepare_conda_runtime(tmp_path, image="image@sha256:abc", proxy="proxy")
    assert (tmp_path / "bootstrap.json").exists()
    assert not (tmp_path / "complete.json").exists()
    fail = False
    conda_runtime.prepare_conda_runtime(tmp_path, image="image@sha256:abc", proxy="proxy")
    assert sum("conda=26.7.2" in script for script in calls) == 1
    count = len(calls)
    conda_runtime.prepare_conda_runtime(tmp_path, image="image@sha256:abc", proxy="proxy")
    assert len(calls) == count
    (tmp_path / "runtime.tgz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="runtime changed"):
        conda_runtime.prepare_conda_runtime(tmp_path, image="image@sha256:abc", proxy="proxy")
