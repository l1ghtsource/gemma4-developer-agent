import fcntl
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any


class DependencyDeferred(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__("Dependency preparation deferred: " + reason)


_DEADLINE: ContextVar[float | None] = ContextVar("dependency_deadline", default=None)
_NETWORK_AVAILABLE: ContextVar[bool] = ContextVar("dependency_network_available", default=True)


def remaining_timeout(default: float) -> float:
    deadline = _DEADLINE.get()
    if deadline is None:
        return default
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DependencyDeferred("time_budget")
    return min(default, remaining)


def check_dependency_budget() -> None:
    remaining_timeout(1)


def require_package_network() -> None:
    if not _NETWORK_AVAILABLE.get():
        raise DependencyDeferred("package_network_unavailable")


@contextmanager
def dependency_budget(seconds: float, *, network_available: bool = True) -> Iterator[None]:
    if seconds <= 0:
        raise ValueError("Dependency time budget must be positive")
    token = _DEADLINE.set(time.monotonic() + seconds)
    network_token = _NETWORK_AVAILABLE.set(network_available)
    try:
        try:
            yield
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            if not isinstance(error, DependencyDeferred):
                check_dependency_budget()
            raise
        check_dependency_budget()
    finally:
        _DEADLINE.reset(token)
        _NETWORK_AVAILABLE.reset(network_token)


@contextmanager
def dependency_slot(lock: Any) -> Iterator[None]:
    if _DEADLINE.get() is None:
        lock.acquire()
    elif not lock.acquire(timeout=remaining_timeout(5)):
        check_dependency_budget()
        raise DependencyDeferred("shared_environment_busy")
    try:
        check_dependency_budget()
        yield
    finally:
        lock.release()


def dependency_file_lock(file: Any) -> None:
    if _DEADLINE.get() is None:
        fcntl.flock(file, fcntl.LOCK_EX)
        return
    until = time.monotonic() + remaining_timeout(5)
    while True:
        check_dependency_budget()
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= until:
                raise DependencyDeferred("shared_environment_busy") from None
            time.sleep(min(0.1, remaining_timeout(0.1)))
