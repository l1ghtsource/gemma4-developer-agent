import base64
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import struct
import tarfile
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, gettempdir
from typing import Any, BinaryIO
from uuid import uuid4

FORMAT = "gemma4_shared_image_archive_v1"
CHUNK = 1024 * 1024


def sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".partial")
    try:
        with temporary.open("x") as output:
            json.dump(record, output)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def shared_pointer(path: Path) -> Path:
    return path.with_name(path.name + ".shared.json")


@contextmanager
def archive_lock(path: Path) -> Iterator[None]:
    locks = Path(gettempdir()) / f"gemma4-image-locks-{os.getuid()}"
    locks.mkdir(mode=0o700, exist_ok=True)
    key = hashlib.sha256(str(path.absolute()).encode()).hexdigest()
    with (locks / key).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def shared_record(path: Path, expected_sha256: str) -> Path:
    pointer = json.loads(shared_pointer(path).read_text())
    if pointer.get("format") != FORMAT or pointer.get("sha256") != expected_sha256:
        raise ValueError("Pinned environment archive changed")
    reference = Path(pointer["reference"])
    record = json.loads(reference.read_text())
    if record.get("format") != FORMAT or record.get("source_sha256") != expected_sha256:
        raise ValueError("Pinned environment archive changed")
    return reference


@contextmanager
def materialized_archive(path: Path, expected_sha256: str) -> Iterator[Path]:
    """Validate either storage representation and retain a full archive only during use."""
    with archive_lock(path):
        if path.exists():
            if file_digest(path) != expected_sha256:
                raise ValueError("Pinned environment archive changed")
            yield path
            return
        reference = shared_record(path, expected_sha256)
        cache = reference.parent.parent / "temporary-restores"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="archive-", dir=cache) as temporary:
            restored = Path(temporary) / path.name
            restore_image_archive(reference, restored)
            yield restored


def pin_image_archive(source: Path, target: Path, expected_sha256: str) -> None:
    """Keep shared references shared when freezing another evaluator cohort."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with materialized_archive(source, expected_sha256):
        if source.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        else:
            shutil.copyfile(shared_pointer(source), shared_pointer(target))


@contextmanager
def legacy_archive_view(path: Path, expected_sha256: str) -> Iterator[Path]:
    """Expose exact original bytes at the legacy path only while an old loader uses them."""
    with materialized_archive(path, expected_sha256) as restored:
        if path.exists():
            yield path
            return
        path.symlink_to(restored)
        try:
            yield path
        finally:
            if path.is_symlink() and os.readlink(path) == str(restored):
                path.unlink()


def install_legacy_image_reader(sandbox_class: type[Any]) -> None:
    if getattr(sandbox_class, "shared_archive_storage", False):
        return
    original = sandbox_class.image

    def image(self: Any, evidence: Path) -> str:
        record = json.loads((evidence / "image-archive.json").read_text())
        if self.docker("image", "inspect", record["image_id"]).returncode == 0:
            return original(self, evidence)
        with legacy_archive_view(Path(record["path"]), record["sha256"]):
            return original(self, evidence)

    sandbox_class.image = image
    sandbox_class.shared_archive_storage = True


def compact_image_archive(source: Path, store: Path, *, require_single_link: bool = True) -> Path:
    """Replace an archive with a shared reference only after byte-exact restoration."""
    with archive_lock(source):
        if source.is_symlink():
            raise ValueError("Archive compaction requires a regular source file")
        pointer = shared_pointer(source)
        if not source.exists():
            record = json.loads(pointer.read_text())
            return shared_record(source, record["sha256"])
        original_stat = source.stat()
        if require_single_link and original_stat.st_nlink != 1:
            raise ValueError("Archive has pinned legacy hard links")
        reference = pack_image_archive(source, store)
        record = json.loads(reference.read_text())
        cache = store / "temporary-restores"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="verify-", dir=cache) as temporary:
            restore_image_archive(reference, Path(temporary) / source.name)
        current = source.stat()
        if (
            current.st_ino != original_stat.st_ino
            or current.st_dev != original_stat.st_dev
            or current.st_size != original_stat.st_size
            or current.st_mtime_ns != original_stat.st_mtime_ns
            or (require_single_link and current.st_nlink != 1)
        ):
            raise ValueError("Archive changed during compaction")
        payload = {
            "format": FORMAT,
            "reference": str(reference.resolve()),
            "sha256": record["source_sha256"],
            "bytes": record["source_bytes"],
        }
        temporary_pointer = pointer.with_name(pointer.name + "." + uuid4().hex + ".partial")
        try:
            with temporary_pointer.open("x") as output:
                json.dump(payload, output)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            temporary_pointer.replace(pointer)
            descriptor = os.open(source.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
                source.unlink()
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            temporary_pointer.unlink(missing_ok=True)
        return reference


def compact_archive_group(paths: list[Path], store: Path) -> int:
    """Verify one shared inode once, then compact every known hard-link alias."""
    with ExitStack() as locks:
        for path in sorted(paths):
            locks.enter_context(archive_lock(path))
        existing = [path for path in paths if path.exists()]
        if not existing:
            return 0
        source = existing[0]
        original = source.stat()
        if any(path.is_symlink() for path in existing) or original.st_nlink != len(existing):
            raise ValueError("Archive alias group does not cover all legacy hard links")
        for path in existing:
            value = path.stat()
            if (value.st_dev, value.st_ino) != (original.st_dev, original.st_ino):
                raise ValueError("Archive alias group contains different inodes")
        reference = pack_image_archive(source, store)
        record = json.loads(reference.read_text())
        cache = store / "temporary-restores"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="verify-", dir=cache) as temporary:
            restore_image_archive(reference, Path(temporary) / source.name)
        value = source.stat()
        if (value.st_ino, value.st_size, value.st_mtime_ns, value.st_nlink) != (
            original.st_ino,
            original.st_size,
            original.st_mtime_ns,
            len(existing),
        ):
            raise ValueError("Archive alias group changed during compaction")
        payload = {
            "format": FORMAT,
            "reference": str(reference.resolve()),
            "sha256": record["source_sha256"],
            "bytes": record["source_bytes"],
        }
        for path in existing:
            durable_json(shared_pointer(path), payload)
        for path in existing:
            path.unlink()
            sync_directory(path.parent)
        return original.st_size


def migrate_image_archives(
    directory: Path,
    store: Path,
    *,
    protected: set[str],
    workers: int,
    report_path: Path,
    aliases: list[Path] | None = None,
    allow_linked: bool = False,
) -> dict[str, Any]:
    if not 1 <= workers <= 32:
        raise ValueError("Archive migration requires 1..32 workers")
    started = time.time()
    paths = sorted(set(directory.glob("*.tar.gz")) | set(aliases or []))
    groups: dict[tuple[int, int] | Path, list[Path]] = {}
    for path in paths:
        if allow_linked and path.exists() and not path.is_symlink():
            value = path.stat()
            key: tuple[int, int] | Path = (value.st_dev, value.st_ino)
        else:
            key = path
        groups.setdefault(key, []).append(path)
    result: dict[str, Any] = {
        "phase": "running",
        "total": len(paths),
        "compacted": 0,
        "compacted_inode_groups": 0,
        "protected": 0,
        "linked": 0,
        "already_compact": 0,
        "failed": 0,
        "original_bytes_removed": 0,
        "errors": [],
        "store": str(store),
        "started": started,
    }

    def compact(group: list[Path]) -> tuple[str, int, int, str | None]:
        path = group[0]
        try:
            if any(str(p.resolve()) in protected for p in group):
                return "protected", len(group), 0, None
            if not path.exists() and shared_pointer(path).exists():
                return "already_compact", len(group), 0, None
            value = path.stat()
            if value.st_nlink != 1 and not allow_linked:
                return "linked", len(group), 0, None
            if allow_linked:
                removed = compact_archive_group(group, store)
            else:
                compact_image_archive(path, store)
                removed = value.st_size
            return "compacted", len(group), removed, None
        except (OSError, EOFError, ValueError, RuntimeError, tarfile.TarError, zlib.error) as error:
            return "failed", len(group), 0, f"{path.name}: {type(error).__name__}: {error}"

    durable_json(report_path, result)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(compact, group) for group in groups.values()]
        for future in as_completed(futures):
            state, count, size, error = future.result()
            result[state] += count
            if state == "compacted":
                result["compacted_inode_groups"] += 1
            result["original_bytes_removed"] += size
            if error:
                result["errors"].append(error)
            result["updated"] = time.time()
            durable_json(report_path, result)
    result.update(phase="complete", finished=time.time())
    durable_json(report_path, result)
    return result


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_exact(stream: BinaryIO | gzip.GzipFile, size: int) -> bytes:
    result = bytearray()
    while len(result) < size:
        value = stream.read(size - len(result))
        if not value:
            raise ValueError("Truncated image archive")
        result.extend(value)
    return bytes(result)


def gzip_header(path: Path) -> bytes:
    with path.open("rb") as stream:
        header = bytearray(read_exact(stream, 10))
        if header[:3] != b"\x1f\x8b\x08" or header[3] & 0xE0 or header[8] != 4:
            raise ValueError("Image compaction requires a level-1 gzip archive")
        flags = header[3]
        if flags & 4:
            extra = read_exact(stream, 2)
            header.extend(extra)
            header.extend(read_exact(stream, struct.unpack("<H", extra)[0]))
        for flag in (8, 16):
            if flags & flag:
                while True:
                    value = read_exact(stream, 1)
                    header.extend(value)
                    if value == b"\0":
                        break
                    if len(header) > 65536:
                        raise ValueError("Image gzip header is too large")
        if flags & 2:
            header.extend(read_exact(stream, 2))
        return bytes(header)


def pack_image_archive(source: Path, store: Path) -> Path:
    original = file_digest(source)
    reference = store / "archives" / (original + ".json")
    if reference.exists():
        return reference
    header = gzip_header(source)
    blobs = store / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    entries = []
    with gzip.open(source, "rb") as stream:
        while True:
            raw_header = read_exact(stream, 512)
            if raw_header == b"\0" * 512:
                footer = raw_header + stream.read()
                if len(footer) > CHUNK or any(footer):
                    raise ValueError("Unexpected image tar footer")
                break
            member = tarfile.TarInfo.frombuf(raw_header, "utf-8", "surrogateescape")
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise ValueError("Unsupported image archive member")
            hint = (
                path.name
                if member.isfile()
                and len(path.parts) == 3
                and path.parts[:2] == ("blobs", "sha256")
                else None
            )
            if hint is not None and (
                len(hint) != 64 or any(c not in "0123456789abcdef" for c in hint)
            ):
                raise ValueError("Invalid OCI blob digest")
            temporary = blobs / (uuid4().hex + ".partial")
            known = hint is not None and (blobs / (hint + ".gz")).exists()
            digest = hashlib.sha256()
            try:
                with temporary.open("xb") as target:
                    with gzip.GzipFile(
                        filename="", fileobj=target, mode="wb", compresslevel=1, mtime=0
                    ) as compressed:
                        remaining = member.size
                        while remaining:
                            data = read_exact(stream, min(CHUNK, remaining))
                            digest.update(data)
                            if not known:
                                compressed.write(data)
                            remaining -= len(data)
                    target.flush()
                    os.fsync(target.fileno())
                key = digest.hexdigest()
                if hint is not None and key != hint:
                    raise ValueError("OCI blob differs from its declared digest")
                if member.size and not known:
                    with suppress(FileExistsError):
                        os.link(temporary, blobs / (key + ".gz"))
            finally:
                temporary.unlink(missing_ok=True)
            padding = read_exact(stream, (-member.size) % 512)
            entries.append(
                {
                    "header": base64.b64encode(raw_header).decode(),
                    "blob": key if member.size else None,
                    "size": member.size,
                    "padding": base64.b64encode(padding).decode(),
                }
            )
    with source.open("rb") as stream:
        stream.seek(-8, 2)
        trailer = stream.read(8)
    sync_directory(blobs)
    durable_json(
        reference,
        {
            "format": FORMAT,
            "store": str(store.resolve()),
            "source_name": source.name,
            "source_sha256": original,
            "source_bytes": source.stat().st_size,
            "zlib_encoder": zlib.ZLIB_RUNTIME_VERSION,
            "gzip_header": base64.b64encode(header).decode(),
            "gzip_trailer": base64.b64encode(trailer).decode(),
            "tar_footer": base64.b64encode(footer).decode(),
            "entries": entries,
        },
    )
    return reference


def restore_image_archive(reference: Path, target: Path) -> None:
    record = json.loads(reference.read_text())
    if record["format"] != FORMAT:
        raise ValueError("Unknown shared image archive format")
    blobs = Path(record["store"]) / "blobs"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid4().hex + ".partial")
    compressor = zlib.compressobj(1, zlib.DEFLATED, -zlib.MAX_WBITS)
    buffered = bytearray()
    checksum = 0
    total = 0
    try:
        with temporary.open("xb") as output:
            output.write(base64.b64decode(record["gzip_header"], validate=True))

            def emit(data: bytes) -> None:
                nonlocal checksum, total
                checksum = zlib.crc32(data, checksum)
                total += len(data)
                buffered.extend(data)
                while len(buffered) >= CHUNK:
                    output.write(compressor.compress(bytes(buffered[:CHUNK])))
                    del buffered[:CHUNK]

            for entry in record["entries"]:
                raw_header = base64.b64decode(entry["header"], validate=True)
                if len(raw_header) != 512:
                    raise ValueError("Invalid stored tar header")
                member = tarfile.TarInfo.frombuf(raw_header, "utf-8", "surrogateescape")
                if member.size != entry["size"]:
                    raise ValueError("Stored member size changed")
                emit(raw_header)
                if entry["blob"] is not None:
                    key = entry["blob"]
                    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                        raise ValueError("Invalid shared blob digest")
                    digest = hashlib.sha256()
                    remaining = member.size
                    with gzip.open(blobs / (key + ".gz"), "rb") as stream:
                        while remaining:
                            value = read_exact(stream, min(CHUNK, remaining))
                            emit(value)
                            digest.update(value)
                            remaining -= len(value)
                        if stream.read(1) or digest.hexdigest() != key:
                            raise ValueError("Shared image blob changed")
                elif member.size:
                    raise ValueError("Stored member has no blob")
                padding = base64.b64decode(entry["padding"], validate=True)
                if len(padding) != (-member.size) % 512:
                    raise ValueError("Stored tar padding changed")
                emit(padding)
            emit(base64.b64decode(record["tar_footer"], validate=True))
            output.write(compressor.compress(bytes(buffered)))
            output.write(compressor.flush())
            trailer = struct.pack("<II", checksum, total & 0xFFFFFFFF)
            if trailer != base64.b64decode(record["gzip_trailer"], validate=True):
                raise ValueError("Shared archive CRC or length changed")
            output.write(trailer)
            output.flush()
            os.fsync(output.fileno())
        if file_digest(temporary) != record["source_sha256"]:
            raise ValueError("Restored archive differs from its original SHA256")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
