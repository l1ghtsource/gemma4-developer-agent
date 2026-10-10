import signal
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest

from gemma4_agent.traces import serving
from gemma4_agent.traces.serving import replica_environment, serve_forever, start_servers


class FakeConfig:
    def __init__(self, **fields: Any) -> None:
        self.port = fields["port"]


class FakeServer:
    started: ClassVar[list["FakeServer"]] = []
    failing_ports: ClassVar[set[int]] = set()
    parser_directories: ClassVar[list[Path]] = []

    def __init__(self, config: FakeConfig) -> None:
        self.port = config.port
        self.log_path = ""
        self.stopped = False
        FakeServer.started.append(self)

    def build_env(self) -> dict[str, str]:
        return {"PATH": "/bin"}

    def start(self) -> bool:
        return self.port not in FakeServer.failing_ports

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def fake_vllm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> type[FakeServer]:
    FakeServer.started = []
    FakeServer.failing_ports = set()
    FakeServer.parser_directories = []
    module = types.ModuleType("adk_submission")
    module.__dict__.update(VllmConfig=FakeConfig, VllmServer=FakeServer)
    monkeypatch.setitem(sys.modules, "adk_submission", module)

    def fake_parser_overlay(root: Path, output: Path) -> tuple[Path, dict[str, Any]]:
        output.mkdir(parents=True)
        FakeServer.parser_directories.append(output)
        return output, {}

    monkeypatch.setattr(serving, "verified_serving_overlay", lambda root: (tmp_path, {}))
    monkeypatch.setattr(serving, "build_parser_overlay", fake_parser_overlay)
    monkeypatch.setattr(serving, "apply_serving_overlay", lambda server, wheel: None)
    monkeypatch.setattr(serving, "apply_parser_overlay", lambda server, directory: None)
    monkeypatch.setattr(
        serving.httpx,
        "get",
        lambda *args, **kwargs: types.SimpleNamespace(raise_for_status=lambda: None),
    )
    return FakeServer


@pytest.fixture
def restore_sigterm() -> Iterator[None]:
    previous = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, previous)


def test_replica_environment_prepends_the_compat_libraries() -> None:
    environment = replica_environment({"LD_LIBRARY_PATH": "/x"}, 7, Path("/c"))
    assert environment["LD_LIBRARY_PATH"] == "/c:/x"
    assert environment["CUDA_VISIBLE_DEVICES"] == "7"
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["VLLM_HOST_IP"] == "127.0.0.1"


def test_replica_environment_without_existing_library_path() -> None:
    assert replica_environment({}, 6, Path("/c"))["LD_LIBRARY_PATH"] == "/c"
    assert replica_environment({"LD_LIBRARY_PATH": ""}, 6, Path("/c"))["LD_LIBRARY_PATH"] == "/c"


def test_replica_environment_leaves_library_path_alone_without_compat() -> None:
    assert replica_environment({"LD_LIBRARY_PATH": "/x"}, 6, None)["LD_LIBRARY_PATH"] == "/x"
    assert "LD_LIBRARY_PATH" not in replica_environment({}, 6, None)


def test_start_servers_checks_the_compat_directory_first(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="CUDA compatibility"):
        start_servers(tmp_path, tmp_path / "diag", [6], 8600, cuda_compat=tmp_path / "missing")


def test_run_directories_are_unique_per_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serving.time, "strftime", lambda pattern: "20260101-000000")
    names = [serving.new_run_directory(tmp_path).name for _ in range(3)]
    assert names == ["20260101-000000", "20260101-000000-1", "20260101-000000-2"]


def test_start_servers_logs_into_a_fresh_run_directory(
    tmp_path: Path, fake_vllm: type[FakeServer]
) -> None:
    diagnostic = tmp_path / "diag"
    first = start_servers(tmp_path, diagnostic, [6, 7], 8600)
    second = start_servers(tmp_path, diagnostic, [6, 7], 8600)
    assert [server.port for server in first] == [8600, 8601]
    first_log, second_log = Path(first[1].log_path), Path(second[1].log_path)
    assert first_log.name == "vllm-gpu7.log"
    assert first_log.parent != second_log.parent
    assert first_log.parent.parent == diagnostic
    assert [path.parent for path in fake_vllm.parser_directories] == [
        first_log.parent,
        second_log.parent,
    ]
    assert first[0].build_env()["CUDA_VISIBLE_DEVICES"] == "6"


def test_start_servers_stops_every_replica_when_one_fails(
    tmp_path: Path, fake_vllm: type[FakeServer]
) -> None:
    fake_vllm.failing_ports = {8601}
    with pytest.raises(RuntimeError, match="GPU 7 failed to start"):
        start_servers(tmp_path, tmp_path / "diag", [6, 7], 8600)
    assert [server.stopped for server in fake_vllm.started] == [True, True]


def test_serve_forever_stops_replicas_on_sigterm(
    tmp_path: Path,
    fake_vllm: type[FakeServer],
    monkeypatch: pytest.MonkeyPatch,
    restore_sigterm: None,
) -> None:
    monkeypatch.setattr(serving.time, "sleep", lambda seconds: signal.raise_signal(signal.SIGTERM))
    with pytest.raises(SystemExit) as stopped:
        serve_forever(tmp_path, tmp_path / "diag", [6, 7], 8600)
    assert stopped.value.code == 0
    assert [server.stopped for server in fake_vllm.started] == [True, True]
