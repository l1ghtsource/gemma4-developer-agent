import subprocess
import tomllib
from pathlib import Path
from typing import ClassVar, cast
from urllib.request import OpenerDirector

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

    def resolve(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if Path(command[-1]).read_text().strip() == "first":
            entered.set()
            assert release.wait(5)
        else:
            second_entered.set()
        return subprocess.CompletedProcess(command, 1, "", "resolver stopped")

    monkeypatch.setattr(wheelhouse.subprocess, "run", resolve)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(wheelhouse.prepare_wheelhouse, ["first"], tmp_path, "proxy")
        assert entered.wait(5)
        second = pool.submit(wheelhouse.prepare_wheelhouse, ["second"], tmp_path, "proxy")
        try:
            assert not second_entered.wait(0.1)
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="resolver stopped"):
            first.result()
        with pytest.raises(RuntimeError, match="resolver stopped"):
            second.result()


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


@pytest.mark.parametrize("honor_range", [False, True])
def test_package_download_resumes_or_restarts_and_checks_full_hash(
    tmp_path: Path, honor_range: bool
) -> None:
    import io

    from gemma4_agent.data_pipeline.models import sha256

    payload = b"verified complete wheel"
    partial = tmp_path / "wheel.partial"
    partial.write_bytes(payload[:8])

    class Response(io.BytesIO):
        status = 206 if honor_range else 200
        headers: ClassVar[dict[str, str]] = {
            "Content-Length": str(len(payload) - 8 if honor_range else len(payload)),
            "Content-Range": f"bytes 8-{len(payload) - 1}/{len(payload)}",
        }

    class Opener:
        def open(self, request, timeout):
            assert request.get_header("Range") == "bytes=8-"
            return Response(payload[8:] if honor_range else payload)

    wheelhouse.download_package(
        cast(OpenerDirector, Opener()),
        "https://files.pythonhosted.org/wheel",
        partial,
        sha256(payload),
    )
    assert partial.read_bytes() == payload


def test_truncated_package_is_retained_for_resume(tmp_path: Path) -> None:
    import io

    from gemma4_agent.data_pipeline.models import sha256

    class Response(io.BytesIO):
        status = 200
        headers: ClassVar[dict[str, str]] = {"Content-Length": "100"}

    class Opener:
        def open(self, request, timeout):
            return Response(b"prefix")

    partial = tmp_path / "wheel.partial"
    with pytest.raises(RuntimeError, match="partial retained"):
        wheelhouse.download_package(
            cast(OpenerDirector, Opener()),
            "https://files.pythonhosted.org/wheel",
            partial,
            sha256(b"full wheel"),
        )
    assert partial.read_bytes() == b"prefix"


def test_duplicate_environments_do_not_starve_independent_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()
    independent = threading.Event()
    monkeypatch.setattr(wheelhouse, "_PACKAGE_SLOTS", threading.BoundedSemaphore(2))

    def prepare(
        requirements: list[str], *_args: object, **_kwargs: object
    ) -> tuple[Path, list[str]]:
        if requirements == ["same"]:
            entered.set()
            assert release.wait(5)
        else:
            independent.set()
        return tmp_path, requirements

    monkeypatch.setattr(wheelhouse, "_prepare_wheelhouse", prepare)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(wheelhouse.prepare_wheelhouse, ["same"], tmp_path, "proxy")
        assert entered.wait(5)
        second = pool.submit(wheelhouse.prepare_wheelhouse, ["same"], tmp_path, "proxy")
        third = pool.submit(wheelhouse.prepare_wheelhouse, ["independent"], tmp_path, "proxy")
        try:
            assert independent.wait(2)
        finally:
            release.set()
        assert first.result() == (tmp_path, ["same"])
        assert second.result() == (tmp_path, ["same"])
        assert third.result() == (tmp_path, ["independent"])
