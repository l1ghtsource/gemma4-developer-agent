import os
from typing import Any


def crash_on_two(value: int) -> int:
    if value == 2:
        os._exit(9)
    return value * 10


def crash(job: Any) -> None:
    os._exit(9)


def child_pid(value: int) -> int:
    return os.getpid()
