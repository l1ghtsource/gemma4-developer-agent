import subprocess
from collections.abc import Iterator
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
