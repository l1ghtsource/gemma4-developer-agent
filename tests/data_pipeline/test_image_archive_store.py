import gzip
import hashlib
import io
import json
import random
import subprocess
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.image_archive_store import (
    compact_image_archive,
    install_legacy_image_reader,
    legacy_archive_view,
    materialized_archive,
    migrate_image_archives,
    pack_image_archive,
    pin_image_archive,
    restore_image_archive,
    shared_pointer,
)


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


def test_compaction_keeps_digest_and_removes_temporary_restores(tmp_path: Path) -> None:
    path = tmp_path / "original.tar.gz"
    create_archive(path, {"manifest.json": b"retained image"})
    original = path.read_bytes()
    expected = hashlib.sha256(original).hexdigest()
    reference = compact_image_archive(path, tmp_path / "store")
    assert not path.exists()
    assert shared_pointer(path).exists()
    with materialized_archive(path, expected) as restored:
        assert restored.read_bytes() == original
    assert not restored.exists()
    assert list((tmp_path / "store/temporary-restores").iterdir()) == []
    assert compact_image_archive(path, tmp_path / "store") == reference


def test_legacy_hardlinks_and_corrupt_restore_keep_original(tmp_path: Path) -> None:
    path = tmp_path / "original.tar.gz"
    create_archive(path, {"manifest.json": b"retained image"})
    original = path.read_bytes()
    alias = tmp_path / "frozen.tar.gz"
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="legacy hard links"):
        compact_image_archive(path, tmp_path / "store")
    alias.unlink()
    pack_image_archive(path, tmp_path / "store")
    next((tmp_path / "store/blobs").glob("*.gz")).write_bytes(gzip.compress(b"invalid blob"))
    with pytest.raises(ValueError, match=r"Truncated image archive|Shared image blob changed"):
        compact_image_archive(path, tmp_path / "store")
    assert path.read_bytes() == original
    assert not shared_pointer(path).exists()


def test_frozen_shared_archive_keeps_reference_and_parent_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "source.tar.gz"
    create_archive(source, {"manifest.json": b"retained image"})
    original = source.read_bytes()
    expected = hashlib.sha256(original).hexdigest()
    compact_image_archive(source, tmp_path / "store")
    pointer = shared_pointer(source).read_bytes()
    target = tmp_path / "child/image-archives/source.tar.gz"
    pin_image_archive(source, target, expected)
    assert not target.exists()
    assert shared_pointer(target).read_bytes() == pointer
    assert shared_pointer(source).read_bytes() == pointer
    with materialized_archive(target, expected) as restored:
        assert restored.read_bytes() == original
    with pytest.raises(ValueError, match="archive changed"), materialized_archive(target, "0" * 64):
        pass


def test_migration_preserves_protected_legacy_archives(tmp_path: Path) -> None:
    directory = tmp_path / "images"
    directory.mkdir()
    paths = [directory / f"image-{i}.tar.gz" for i in range(3)]
    for path in paths:
        create_archive(path, {"manifest.json": b"retained image"})
    (tmp_path / "frozen.tar.gz").hardlink_to(paths[1])
    result = migrate_image_archives(
        directory,
        tmp_path / "store",
        protected={str(paths[0])},
        workers=2,
        report_path=tmp_path / "progress.json",
    )
    assert result["phase"] == "complete"
    assert [result[k] for k in ["protected", "linked", "compacted", "failed"]] == [1, 1, 1, 0]
    assert paths[0].exists()
    assert paths[1].exists()
    assert not paths[2].exists()


def test_legacy_loader_sees_original_path_without_permanent_restore(tmp_path: Path) -> None:
    path = tmp_path / "legacy.tar.gz"
    create_archive(path, {"manifest.json": b"original legacy image"})
    original = path.read_bytes()
    expected = hashlib.sha256(original).hexdigest()
    compact_image_archive(path, tmp_path / "store")
    with legacy_archive_view(path, expected):
        assert path.is_symlink()
        assert path.read_bytes() == original
    assert not path.exists()
    assert not path.is_symlink()

    class LegacySandbox:
        def docker(self, *args):
            return subprocess.CompletedProcess(args, 1)

        def image(self, evidence):
            archive = json.loads((evidence / "image-archive.json").read_text())
            assert Path(archive["path"]).read_bytes() == original
            return "unchanged original loader"

    (tmp_path / "image-archive.json").write_text(
        json.dumps(
            {
                "path": str(path),
                "sha256": expected,
                "image_id": "sha256:" + "a" * 64,
            }
        )
    )
    install_legacy_image_reader(LegacySandbox)
    install_legacy_image_reader(LegacySandbox)
    assert LegacySandbox().image(tmp_path) == "unchanged original loader"
    assert not path.exists()


def test_all_aliases_can_be_compacted_without_changing_archive_bytes(tmp_path: Path) -> None:
    directory = tmp_path / "images"
    directory.mkdir()
    path = directory / "original.tar.gz"
    create_archive(path, {"manifest.json": b"original legacy image"})
    original = path.read_bytes()
    expected = hashlib.sha256(original).hexdigest()
    alias = tmp_path / "frozen/image-archives/original.tar.gz"
    alias.parent.mkdir(parents=True)
    alias.hardlink_to(path)
    result = migrate_image_archives(
        directory,
        tmp_path / "store",
        protected=set(),
        workers=2,
        report_path=tmp_path / "progress.json",
        aliases=[alias],
        allow_linked=True,
    )
    assert result["compacted"] == 2
    assert result["failed"] == 0
    for source in [path, alias]:
        assert not source.exists()
        with materialized_archive(source, expected) as restored:
            assert restored.read_bytes() == original


@pytest.mark.parametrize("corruption", ["truncated", "deflate", "tar"])
def test_invalid_archive_does_not_stop_other_migrations(tmp_path: Path, corruption: str) -> None:
    directory = tmp_path / "images"
    directory.mkdir()
    broken = directory / "broken.tar.gz"
    if corruption == "truncated":
        create_archive(broken, {"manifest.json": b"original image"})
        broken.write_bytes(broken.read_bytes()[:-8])
    elif corruption == "deflate":
        broken.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x04\xff\x07" + b"\0" * 8)
    else:
        broken.write_bytes(gzip.compress(b"invalid tar header" + b"X" * 512, compresslevel=1))
    original = broken.read_bytes()
    valid = directory / "valid.tar.gz"
    create_archive(valid, {"manifest.json": b"retained image"})
    result = migrate_image_archives(
        directory,
        tmp_path / "store",
        protected=set(),
        workers=32,
        report_path=tmp_path / "progress.json",
    )
    assert result["phase"] == "complete"
    assert result["failed"] == 1
    assert result["compacted"] == 1
    assert broken.read_bytes() == original
    assert not shared_pointer(broken).exists()
    assert not valid.exists()
