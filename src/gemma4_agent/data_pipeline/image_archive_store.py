import base64
import gzip
import hashlib
import json
import os
import struct
import tarfile
import zlib
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from uuid import uuid4

from gemma4_agent.data_pipeline.models import write_json

FORMAT = "gemma4_shared_image_archive_v1"
CHUNK = 1024 * 1024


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
    write_json(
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
