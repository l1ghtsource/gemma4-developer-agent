import os
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager


class Activity:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active: dict[int, tuple[str, float]] = {}
        self.seconds: dict[str, float] = {}
        self.completed: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.archives = threading.Semaphore(4)
        try:
            self.download_limit = int(os.environ.get("GEMMA4_GIT_DOWNLOADS", "8"))
        except ValueError:
            raise ValueError("GEMMA4_GIT_DOWNLOADS must be between 1 and 128") from None
        if not 1 <= self.download_limit <= 128:
            raise ValueError("GEMMA4_GIT_DOWNLOADS must be between 1 and 128")
        self.downloads = threading.Semaphore(self.download_limit)

    def failed(self, name: str) -> None:
        with self.lock:
            self.errors[name] += 1

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        thread = threading.get_ident()
        start = time.monotonic()
        with self.lock:
            self.active[thread] = (name, start)
        try:
            yield
        finally:
            with self.lock:
                self.active.pop(thread, None)
                self.seconds[name] = self.seconds.get(name, 0) + time.monotonic() - start
                self.completed[name] += 1

    def report(self) -> dict[str, object]:
        with self.lock:
            return {
                "active_phases": dict(Counter(name for name, _ in self.active.values())),
                "phase_seconds": {name: round(value, 1) for name, value in self.seconds.items()},
                "phase_completed": dict(self.completed),
                "phase_errors": dict(self.errors),
                "git_download_limit": self.download_limit,
                "oldest_phase_seconds": round(
                    max((time.monotonic() - start for _, start in self.active.values()), default=0),
                    1,
                ),
            }


activity = Activity()
