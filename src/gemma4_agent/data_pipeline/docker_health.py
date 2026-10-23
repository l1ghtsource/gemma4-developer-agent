import shutil
import subprocess
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any


class DockerRuntime:
    def __init__(
        self, image: str, *, control_storage: Path | None = None, minimum_free_gib: float = 1
    ) -> None:
        self.image = image
        self.control_storage = control_storage
        self.minimum_free_gib = minimum_free_gib
        self.lock = threading.Lock()
        self.checked: float | None = None
        self.available = False
        self.error: str | None = None

    def healthy(self) -> bool:
        with self.lock:
            if self.checked is not None and time.monotonic() - self.checked < 60:
                return self.available
            self.available = False
            name = "gemma4-health-" + uuid.uuid4().hex
            launched = False
            try:
                if self.control_storage is not None:
                    free = shutil.disk_usage(self.control_storage).free / 1024**3
                    if free < self.minimum_free_gib:
                        raise RuntimeError(
                            f"Docker control storage {self.control_storage}: "
                            f"{free:.2f} GiB free, requires {self.minimum_free_gib:.2f} GiB"
                        )
                launched = True
                result = subprocess.run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--pull=never",
                        "--name",
                        name,
                        "--network=none",
                        "--memory=128m",
                        "--pids-limit=32",
                        self.image,
                        "python",
                        "-c",
                        "import tempfile; f=tempfile.TemporaryFile(); "
                        "f.write(b'x'*1048576); f.flush(); f.close()",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if result.returncode:
                    raise RuntimeError((result.stdout + result.stderr)[-2000:])
                self.available, self.error = True, None
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                self.error = str(error)[-2000:]
            finally:
                if launched:
                    with suppress(OSError, subprocess.TimeoutExpired):
                        subprocess.run(
                            ["docker", "rm", "--force", name],
                            capture_output=True,
                            timeout=10,
                        )
                self.checked = time.monotonic()
            return self.available

    def invalidate(self, detail: str) -> None:
        with self.lock:
            self.available = False
            self.error = detail[-2000:]
            self.checked = time.monotonic()

    def report(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": "ready" if self.available else "waiting_for_docker_runtime",
                "error": self.error,
                "control_storage": str(self.control_storage) if self.control_storage else None,
                "minimum_free_gib": self.minimum_free_gib,
                "queue_preserved": True,
            }
