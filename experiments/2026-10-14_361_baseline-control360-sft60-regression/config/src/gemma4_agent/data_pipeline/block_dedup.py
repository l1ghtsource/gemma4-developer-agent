import fcntl
import hashlib
import os
import stat
import struct
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIDEDUPERANGE = 0xC0189436
RANGE_BYTES = 16 * 1024 * 1024
EXCLUDED_DIRECTORIES = {".git", "node_modules", "__pycache__", "merged", "work"}


@dataclass(frozen=True)
class FileEntry:
    path: Path
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def inspect(cls, path: Path) -> "FileEntry":
        value = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(value.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        return cls(
            path, value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns
        )


def archive_file(path: Path) -> bool:
    return (
        path.name.endswith(".whl")
        or path.name == "snapshot.tgz"
        or ("image-archives" in path.parts and path.name.endswith(".tar.gz"))
        or ("snapshots" in path.parts and path.name.endswith((".tar.gz", ".tgz")))
    )


def scan_files(
    roots: list[Path], *, minimum_bytes: int, all_files: bool, errors: list[str]
) -> Iterator[FileEntry]:
    for root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"Root must be a real directory: {root}")
        device = root.stat().st_dev
        for directory, children, filenames in os.walk(
            root, followlinks=False, onerror=lambda error: errors.append(str(error))
        ):
            parent = Path(directory)
            retained = []
            for child in children:
                path = parent / child
                try:
                    value = path.stat(follow_symlinks=False)
                    if (
                        child not in EXCLUDED_DIRECTORIES
                        and stat.S_ISDIR(value.st_mode)
                        and value.st_dev == device
                    ):
                        retained.append(child)
                except OSError as error:
                    errors.append(str(error))
            children[:] = retained
            for filename in filenames:
                path = parent / filename
                if not all_files and not archive_file(path):
                    continue
                try:
                    entry = FileEntry.inspect(path)
                    if entry.device == device and entry.size >= minimum_bytes:
                        yield entry
                except ValueError:
                    continue
                except OSError as error:
                    errors.append(str(error))


def file_hash(entry: FileEntry, *, sample: bool) -> str:
    descriptor = os.open(entry.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        if FileEntry.inspect(entry.path) != entry:
            raise ValueError(f"File changed during scan: {entry.path}")
        if sample:
            digest = hashlib.sha256(source.read(65536))
            source.seek(max(0, entry.size - 65536))
            digest.update(source.read(65536))
        else:
            digest = hashlib.file_digest(source, "sha256")
        value = os.fstat(source.fileno())
        if (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) != (
            entry.device,
            entry.inode,
            entry.size,
            entry.mtime_ns,
            entry.ctime_ns,
        ):
            raise ValueError(f"File changed during hashing: {entry.path}")
        return digest.hexdigest()


def deduplicate_pair(source: FileEntry, target: FileEntry) -> int:
    """Ask Linux to compare and share blocks atomically, retaining independent inodes."""
    if source.device != target.device or source.size != target.size:
        raise ValueError("Deduplication requires the same filesystem and file size")
    if source.inode == target.inode:
        return 0
    source_fd = os.open(source.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        target_fd = os.open(target.path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            for fd, entry in [(source_fd, source), (target_fd, target)]:
                value = os.fstat(fd)
                if (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns) != (
                    entry.device,
                    entry.inode,
                    entry.size,
                    entry.mtime_ns,
                ) or not stat.S_ISREG(value.st_mode):
                    raise ValueError(f"File changed before deduplication: {entry.path}")
            offset = 0
            while offset < source.size:
                request = bytearray(
                    struct.pack("=QQHHI", offset, min(RANGE_BYTES, source.size - offset), 1, 0, 0)
                    + struct.pack("=qQQiI", target_fd, offset, 0, 0, 0)
                )
                fcntl.ioctl(source_fd, FIDEDUPERANGE, request, True)
                _, _, shared, status, _ = struct.unpack_from("=qQQiI", request, 24)
                if status < 0:
                    raise OSError(-status, os.strerror(-status), str(target.path))
                if status != 0 or shared == 0:
                    raise ValueError(f"Kernel rejected different or empty range: {target.path}")
                offset += shared
            return offset
        finally:
            os.close(target_fd)
    finally:
        os.close(source_fd)


def deduplicate_files(
    roots: list[Path],
    *,
    minimum_bytes: int = 1024 * 1024,
    all_files: bool = False,
    apply: bool = False,
    report: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if minimum_bytes <= 0:
        raise ValueError("minimum_bytes must be positive")
    started = time.monotonic()
    errors: list[str] = []
    counts: dict[str, Any] = {
        "apply": apply,
        "roots": [str(root) for root in roots],
        "files": 0,
        "unique_inodes": 0,
        "already_hardlinked_paths": 0,
        "hashed_files": 0,
        "duplicate_files": 0,
        "duplicate_bytes": 0,
        "kernel_shared_bytes": 0,
        "completed_files": 0,
    }
    groups: dict[tuple[int, int], list[FileEntry]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    last_report = started

    def progress(phase: str) -> None:
        nonlocal last_report
        now = time.monotonic()
        if report is not None and (now - last_report >= 10 or phase == "complete"):
            report(
                {
                    **counts,
                    "phase": phase,
                    "elapsed_seconds": now - started,
                    "errors": errors[:100],
                    "error_count": len(errors),
                }
            )
            last_report = now

    for entry in scan_files(roots, minimum_bytes=minimum_bytes, all_files=all_files, errors=errors):
        counts["files"] += 1
        identity = (entry.device, entry.inode)
        if identity in seen:
            counts["already_hardlinked_paths"] += 1
        else:
            seen.add(identity)
            groups[(entry.device, entry.size)].append(entry)
            counts["unique_inodes"] += 1
        progress("scan")
    for entries in groups.values():
        if len(entries) < 2:
            continue
        sampled: dict[str, list[FileEntry]] = defaultdict(list)
        for entry in entries:
            try:
                sampled[file_hash(entry, sample=True)].append(entry)
            except (OSError, ValueError) as error:
                errors.append(str(error))
            progress("sample")
        for candidates in sampled.values():
            if len(candidates) < 2:
                continue
            canonical: dict[str, FileEntry] = {}
            for entry in candidates:
                try:
                    digest = file_hash(entry, sample=False)
                    counts["hashed_files"] += 1
                    source = canonical.get(digest)
                    if source is None:
                        canonical[digest] = entry
                        continue
                    counts["duplicate_files"] += 1
                    counts["duplicate_bytes"] += entry.size
                    if apply:
                        counts["kernel_shared_bytes"] += deduplicate_pair(source, entry)
                        counts["completed_files"] += 1
                except (OSError, ValueError) as error:
                    errors.append(str(error))
                progress("deduplicate" if apply else "hash")
    result = {
        **counts,
        "phase": "complete",
        "elapsed_seconds": time.monotonic() - started,
        "errors": errors[:100],
        "error_count": len(errors),
    }
    if report is not None:
        report(result)
    return result
