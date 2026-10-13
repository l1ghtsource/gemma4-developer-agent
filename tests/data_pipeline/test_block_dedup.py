import errno
import os
import struct
import sys
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline import block_dedup


def test_exact_duplicates_and_hardlinks_are_distinguished(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    payload = b"a" * 65536 + b"middle" + b"b" * 65536
    original = first / "package.whl"
    original.write_bytes(payload)
    (second / "renamed.whl").write_bytes(payload)
    os.link(original, second / "linked.whl")
    (second / "different.whl").write_bytes(b"a" * 65536 + b"change" + b"b" * 65536)
    (second / "ignored.log").write_bytes(payload)
    (second / "symlink.whl").symlink_to(original)
    result = block_dedup.deduplicate_files([first, second], minimum_bytes=1)
    assert result["files"] == 4
    assert result["already_hardlinked_paths"] == 1
    assert result["duplicate_files"] == 1
    assert result["duplicate_bytes"] == len(payload)
    assert result["completed_files"] == 0
    assert original.read_bytes() == payload
    assert (second / "renamed.whl").stat().st_ino != original.stat().st_ino


def test_ranges_use_actual_kernel_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"abcd" * 10)
    target.write_bytes(source.read_bytes())
    offsets = []

    def ioctl(fd: int, command: int, request: bytearray, mutate: bool) -> int:
        assert command == block_dedup.FIDEDUPERANGE
        assert mutate
        offset, length, destinations, _, _ = struct.unpack_from("=QQHHI", request)
        assert destinations == 1
        offsets.append(offset)
        struct.pack_into("=Q", request, 40, min(8, length))
        return 0

    monkeypatch.setattr(block_dedup.fcntl, "ioctl", ioctl)
    assert (
        block_dedup.deduplicate_pair(
            block_dedup.FileEntry.inspect(source), block_dedup.FileEntry.inspect(target)
        )
        == 40
    )
    assert offsets == [0, 8, 16, 24, 32]


@pytest.mark.parametrize("status", [1, -errno.EOPNOTSUPP])
def test_kernel_rejections_preserve_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    target.write_bytes(b"original")

    def ioctl(fd: int, command: int, request: bytearray, mutate: bool) -> int:
        struct.pack_into("=i", request, 48, status)
        return 0

    monkeypatch.setattr(block_dedup.fcntl, "ioctl", ioctl)
    with pytest.raises((OSError, ValueError)):
        block_dedup.deduplicate_pair(
            block_dedup.FileEntry.inspect(source), block_dedup.FileEntry.inspect(target)
        )
    assert source.read_bytes() == target.read_bytes() == b"original"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux filesystem ioctl")
def test_real_kernel_sharing_keeps_writes_private(tmp_path: Path) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    payload = os.urandom(1024 * 1024 + 17)
    source.write_bytes(payload)
    target.write_bytes(payload)
    try:
        shared = block_dedup.deduplicate_pair(
            block_dedup.FileEntry.inspect(source), block_dedup.FileEntry.inspect(target)
        )
    except OSError as error:
        if error.errno in {errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL}:
            pytest.skip(f"Test filesystem does not support deduplication: {error}")
        raise
    assert shared == len(payload)
    assert source.read_bytes() == target.read_bytes() == payload
    assert source.stat().st_ino != target.stat().st_ino
    with target.open("r+b") as output:
        output.write(b"changed")
    assert source.read_bytes() == payload
    assert target.read_bytes() != payload
