import subprocess
import tomllib
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline import wheelhouse


@pytest.mark.parametrize("cpu", [False, True])
def test_only_torch_packages_use_the_explicit_cpu_index(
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
    assert command[command.index("--python-platform") + 1] == "x86_64-manylinux_2_40"
    assert command[command.index("--index-url") + 1] == "https://pypi.org/simple"
    if cpu:
        config = tomllib.loads(Path(command[-1]).read_text())
        assert config["project"]["dependencies"] == requirements
        assert set(config["tool"]["uv"]["sources"]) == {"torch", "torchvision", "torchaudio"}
        assert config["tool"]["uv"]["index"] == [
            {"name": "pytorch-cpu", "url": "https://download.pytorch.org/whl/cpu", "explicit": True}
        ]
        assert "--index-strategy" not in command
    else:
        assert "--index" not in command


def test_package_budget_limits_downloads_without_losing_waiting_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    monkeypatch.setattr(wheelhouse, "_PACKAGE_SLOTS", threading.BoundedSemaphore(1))

    def prepare(
        requirements: list[str], *_args: object, **_kwargs: object
    ) -> tuple[Path, list[str]]:
        if requirements == ["first"]:
            entered.set()
            assert release.wait(5)
        else:
            second_entered.set()
        return tmp_path, requirements

    monkeypatch.setattr(wheelhouse, "_prepare_wheelhouse", prepare)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(wheelhouse.prepare_wheelhouse, ["first"], tmp_path, "proxy")
        assert entered.wait(5)
        second = pool.submit(wheelhouse.prepare_wheelhouse, ["second"], tmp_path, "proxy")
        try:
            assert not second_entered.wait(0.1)
        finally:
            release.set()
        assert first.result() == (tmp_path, ["first"])
        assert second.result() == (tmp_path, ["second"])


def test_retry_clears_only_incomplete_staging_wheels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def resolve(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "resolver stopped")

    monkeypatch.setattr(wheelhouse.subprocess, "run", resolve)
    requirements = ["pytest==8.3.3"]
    for _attempt in range(2):
        with pytest.raises(RuntimeError, match="resolver stopped"):
            wheelhouse.prepare_wheelhouse(requirements, tmp_path, "proxy")
        root = next(tmp_path.glob("*/requirements.in")).parent
        assert not list(root.glob("*.whl"))
        (root / "stale.whl").write_bytes(b"old interrupted resolution")
