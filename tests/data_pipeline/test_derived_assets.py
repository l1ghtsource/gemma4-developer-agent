import tarfile
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.stage import (
    preserve_derived_assets,
    record_source_files,
    restore_derived_assets,
)


def test_fresh_stages_restore_generated_files_without_replacing_base_source(tmp_path: Path) -> None:
    workspace = tmp_path / "build"
    workspace.mkdir()
    (workspace / "source.py").write_text("base source")
    inventory = tmp_path / "inventory.json"
    record_source_files(workspace, inventory)
    (workspace / "version.py").write_text('version = "1.0"')
    (workspace / "source.py").write_text("build mutation must not be retained")
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__/source.pyc").write_bytes(b"bytecode")
    archive = tmp_path / "derived.tgz"
    preserve_derived_assets(workspace, inventory, archive)
    fresh = tmp_path / "stage"
    fresh.mkdir()
    (fresh / "source.py").write_text("base source")
    restore_derived_assets(fresh, archive)
    assert (fresh / "version.py").read_text() == 'version = "1.0"'
    assert (fresh / "source.py").read_text() == "base source"
    assert not (fresh / "__pycache__").exists()
    with pytest.raises(ValueError, match="overwrite"):
        restore_derived_assets(fresh, archive)


def test_derived_archive_cannot_write_outside_workspace(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tgz"
    with tarfile.open(archive, "w:gz") as output:
        output.addfile(tarfile.TarInfo("../outside"))
    workspace = tmp_path / "stage"
    workspace.mkdir()
    with pytest.raises(ValueError, match="escapes"):
        restore_derived_assets(workspace, archive)
    assert not (tmp_path / "outside").exists()
