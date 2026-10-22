import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from gemma4_agent.data_pipeline import package_tunnel


class Child:
    def poll(self) -> None:
        return None

    def wait(self, timeout: float) -> int:
        raise subprocess.TimeoutExpired("ssh", timeout)


def test_tunnel_requires_three_consecutive_failures_and_resets_on_success() -> None:
    outcomes: Iterator[bool] = iter([False, False, True, False, False, False])
    calls = []

    def health() -> bool:
        value = next(outcomes)
        calls.append(value)
        return value

    assert (
        package_tunnel.monitor(cast(subprocess.Popen[bytes], Child()), health, interval=0.01)
        == "unhealthy_tunnel"
    )
    assert calls == [False, False, True, False, False, False]


def test_remote_probe_timeout_is_a_failed_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired("ssh", 20)

    monkeypatch.setattr(package_tunnel.subprocess, "run", timeout)
    assert not package_tunnel.probe("stage-h200-node2", 29199)


def test_unix_tunnel_replaces_abandoned_socket_without_rebinding_health_port() -> None:
    command = package_tunnel.tunnel_command("node", 18094, 29229, "/data/miner/private/tunnel.sock")
    assert "StreamLocalBindUnlink=yes" in command
    assert "StreamLocalBindMask=0177" in command
    assert command[command.index("-R") + 1] == "/data/miner/private/tunnel.sock:127.0.0.1:18094"
    assert not any("29229" in part for part in command)


def test_legacy_tcp_forwarding_remains_supported() -> None:
    command = package_tunnel.tunnel_command("node", 18094, 29209)
    assert command[command.index("-R") + 1] == "127.0.0.1:29209:127.0.0.1:18094"
    assert not any("StreamLocalBind" in part for part in command)


@pytest.mark.parametrize("entry", ["missing", "socket", "file", "symlink", "public"])
def test_socket_cleanup_preserves_non_socket_paths_and_private_directory_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    tmp_path.chmod(0o700)
    path = tmp_path / "t.sock"
    original_run = subprocess.run

    def local_run(
        command: list[str], *, input: str, text: bool, capture_output: bool, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        assert command[-2:] == ["node", "python3 -"]
        assert text
        assert capture_output
        return original_run(
            [sys.executable, "-"], input=input, text=True, capture_output=True, timeout=timeout
        )

    monkeypatch.setattr(package_tunnel.subprocess, "run", local_run)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        if entry == "socket":
            # pytest's macOS paths can exceed the Unix socket pathname limit.
            with tempfile.TemporaryDirectory(prefix="g4-", dir="/tmp") as directory:
                socket_path = Path(directory) / "t.sock"
                listener.bind(str(socket_path))
                listener.listen()
                assert package_tunnel.prepare_remote_socket("node", str(socket_path))
                assert not socket_path.exists()
                assert listener.fileno() >= 0
            return
        if entry == "file":
            path.write_text("keep")
        elif entry == "symlink":
            target = tmp_path / "target"
            target.write_text("keep")
            path.symlink_to(target)
        elif entry == "public":
            tmp_path.chmod(0o755)
        assert package_tunnel.prepare_remote_socket("node", str(path)) == (entry == "missing")
        if entry in {"file", "symlink"}:
            assert path.read_text() == "keep"
