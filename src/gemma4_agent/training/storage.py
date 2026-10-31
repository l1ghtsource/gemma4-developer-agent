import os
import shutil
import tempfile
from pathlib import Path


def check_working_storage(
    workspace: Path,
    directories: dict[str, Path],
    minimum_free_bytes: int,
    minimum_free_inodes: int = 10_000,
) -> dict[str, dict[str, str | int]]:
    """Validate actual writable targets and capacity, including resolved symlinks."""
    root = workspace.resolve(strict=True)
    if minimum_free_bytes < 0 or minimum_free_inodes < 0 or not directories:
        raise ValueError("Invalid storage requirements")
    result: dict[str, dict[str, str | int]] = {}
    for name, directory in directories.items():
        target = directory.resolve(strict=True)
        if not target.is_dir() or not target.is_relative_to(root):
            raise ValueError(f"Working directory escapes workspace: {name}: {target}")
        usage = shutil.disk_usage(target)
        stat = os.statvfs(target)
        if usage.free < minimum_free_bytes or stat.f_favail < minimum_free_inodes:
            raise ValueError(f"Insufficient working storage: {name}: {target}")
        with tempfile.TemporaryFile(dir=target) as probe:
            probe.write(b"storage-write-probe")
            probe.flush()
        result[name] = {
            "path": str(target),
            "device": target.stat().st_dev,
            "free_bytes": usage.free,
            "free_inodes": stat.f_favail,
        }
    return result


def check_ipc_path(directory: Path, suffix_bytes: int = 36) -> int:
    """Linux Unix-domain socket paths can contain at most107 bytes."""
    if suffix_bytes < 1:
        raise ValueError("Invalid socket suffix")
    length = len(os.fsencode(directory.resolve())) + 1 + suffix_bytes
    if length > 107:
        raise ValueError(f"Unix socket path too long: {length} bytes")
    return length
