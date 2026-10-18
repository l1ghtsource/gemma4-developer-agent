import os
import signal
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path

from gemma4_agent.data_pipeline.models import write_json


def supervise(command: list[str], output: Path) -> int:
    stop = threading.Event()
    child: subprocess.Popen[bytes] | None = None

    def terminate(signum: int, frame: object) -> None:
        stop.set()
        if child is not None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    restarts = 0
    while not stop.is_set():
        started = time.time()
        environment = os.environ.copy()
        environment["GEMMA4_MINER_SUPERVISED"] = "1"
        child = subprocess.Popen(command, start_new_session=True, env=environment)
        while child.poll() is None:
            write_json(
                output / "supervisor-status.json",
                {
                    "status": "running",
                    "child_pid": child.pid,
                    "restarts": restarts,
                    "heartbeat_unix": time.time(),
                },
            )
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                continue
        if child.returncode != 0 or stop.is_set():
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
        if stop.is_set():
            return 130
        if child.returncode == 0:
            write_json(
                output / "supervisor-status.json",
                {
                    "status": "complete",
                    "restarts": restarts,
                    "heartbeat_unix": time.time(),
                },
            )
            return 0
        restarts += 1
        delay = min(300, 5 * 2 ** min(restarts, 6))
        write_json(
            output / "supervisor-status.json",
            {
                "status": "restarting",
                "restarts": restarts,
                "last_exit_code": child.returncode,
                "last_run_seconds": time.time() - started,
                "retry_at_unix": time.time() + delay,
            },
        )
        stop.wait(delay)
    return 130
