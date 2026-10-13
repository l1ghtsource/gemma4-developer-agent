import gzip
import hashlib
import io
import json
import random
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.image_archive_store import pack_image_archive, restore_image_archive


def create_archive(path: Path, files: dict[str, bytes]) -> None:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as archive:
        for name, content in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    with (
        path.open("wb") as output,
        gzip.GzipFile(fileobj=output, mode="wb", compresslevel=1, mtime=0) as compressed,
    ):
        stream = io.BytesIO(raw.getvalue())
        while value := stream.read(1024 * 1024):
            compressed.write(value)


def test_shared_layers_restore_both_original_archives_byte_for_byte(tmp_path: Path) -> None:
    shared = random.Random(42).randbytes(2 * 1024 * 1024 + 13)
    name = "blobs/sha256/" + hashlib.sha256(shared).hexdigest()
    paths = [tmp_path / "first.tar.gz", tmp_path / "second.tar.gz"]
    for index, path in enumerate(paths):
        create_archive(path, {name: shared, "index.json": json.dumps({"image": index}).encode()})
        reference = pack_image_archive(path, tmp_path / "store")
        restored = tmp_path / ("restored-" + path.name)
        restore_image_archive(reference, restored)
        assert restored.read_bytes() == path.read_bytes()
    blobs = list((tmp_path / "store/blobs").glob("*.gz"))
    assert len(blobs) == 3
    assert sum(p.stat().st_size for p in blobs) < sum(p.stat().st_size for p in paths) * 0.6


def test_corrupt_shared_layer_cannot_replace_existing_archive(tmp_path: Path) -> None:
    path = tmp_path / "source.tar.gz"
    create_archive(path, {"manifest.json": b"immutable original"})
    reference = pack_image_archive(path, tmp_path / "store")
    blob = next((tmp_path / "store/blobs").glob("*.gz"))
    blob.write_bytes(gzip.compress(b"X" * len(b"immutable original")))
    target = tmp_path / "original-copy.tar.gz"
    target.write_bytes(b"preserve existing output")
    with pytest.raises(ValueError, match="Shared image blob changed"):
        restore_image_archive(reference, target)
    assert target.read_bytes() == b"preserve existing output"
    assert list(tmp_path.glob("*.partial")) == []
