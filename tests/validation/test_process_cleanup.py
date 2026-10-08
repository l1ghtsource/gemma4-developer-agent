import stat
from pathlib import Path

import pytest

from gemma4_agent.evaluation.process_cleanup import remove_sandbox


def test_cleanup_restores_test_created_directory_permissions(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    restricted = sandbox / "pytest" / "bad_perm" / "nested"
    restricted.mkdir(parents=True)
    (restricted / "artifact").write_text("test artifact")
    restricted.parent.chmod(0)
    try:
        remove_sandbox(sandbox)
        assert not sandbox.exists()
    finally:
        if restricted.parent.exists():
            restricted.parent.chmod(stat.S_IRWXU)


def test_cleanup_does_not_follow_links_outside_the_sandbox(tmp_path: Path) -> None:
    sandbox, outside = tmp_path / "sandbox", tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("preserve")
    original = outside.stat().st_mode
    sandbox.mkdir()
    (sandbox / "link").symlink_to(outside, target_is_directory=True)
    restricted = sandbox / "restricted"
    restricted.mkdir()
    restricted.chmod(0)
    try:
        remove_sandbox(sandbox)
        assert (outside / "keep").read_text() == "preserve"
        assert outside.stat().st_mode == original
    finally:
        if restricted.exists():
            restricted.chmod(stat.S_IRWXU)


def test_cleanup_reports_unrecoverable_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(path: Path) -> None:
        raise OSError("Filesystem unavailable")

    monkeypatch.setattr("gemma4_agent.evaluation.process_cleanup.shutil.rmtree", fail)
    with pytest.raises(OSError, match="Filesystem unavailable"):
        remove_sandbox(tmp_path)
