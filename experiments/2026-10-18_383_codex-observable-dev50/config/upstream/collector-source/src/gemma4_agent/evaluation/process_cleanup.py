import os
import shutil
import signal
import stat
import time
from pathlib import Path


def remove_sandbox(path: Path) -> None:
    """Remove a stopped worker's tree, restoring owner access to test-created directories."""
    try:
        shutil.rmtree(path)
    except PermissionError:
        if path.is_symlink():
            raise
        path.chmod(path.stat().st_mode | stat.S_IRWXU)
        for directory, children, _ in os.walk(path, followlinks=False):
            for name in children:
                child = Path(directory) / name
                if not child.is_symlink():
                    child.chmod(child.stat().st_mode | stat.S_IRWXU)
        shutil.rmtree(path)


def cleanup_workers(pid: int, sandbox: Path) -> None:
    """Stop descendants, including detached tool sessions, and orphans in this owned sandbox."""
    table: dict[int, tuple[int, str]] = {}
    selected = {pid}
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            number = int(directory.name)
            table[number] = (int(fields[1]), fields[19])
            cwd = (directory / "cwd").resolve(strict=True)
            if cwd.is_relative_to(sandbox.resolve()):
                selected.add(number)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    while True:
        descendants = {number for number, (parent, _) in table.items() if parent in selected}
        if descendants <= selected:
            break
        selected |= descendants
    selected.discard(os.getpid())
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for number in sorted(selected, reverse=True):
            try:
                actual = (
                    (Path("/proc") / str(number) / "stat").read_text().rsplit(")", 1)[1].split()[19]
                )
                if number in table and actual == table[number][1]:
                    os.kill(number, sig)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if sig == signal.SIGTERM:
            time.sleep(0.5)
