import shutil
from pathlib import Path

import pytest

from gemma4_agent.training.storage import check_ipc_path, check_working_storage


def test_actual_storage_is_checked(tmp_path: Path) -> None:
    target = tmp_path / "native"
    target.mkdir()
    result = check_working_storage(tmp_path, {"native": target}, 1)
    assert result["native"]["path"] == str(target.resolve())
    assert result["native"]["device"] == tmp_path.stat().st_dev
    assert list(target.iterdir()) == []


def test_symlink_to_other_filesystem_is_not_a_working_directory(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace / "native"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        check_working_storage(workspace, {"native": link}, 0)


def test_capacity_is_checked_on_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    actual_usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        "gemma4_agent.training.storage.shutil.disk_usage",
        lambda _: type(actual_usage)(total=100, used=99, free=1),
    )
    with pytest.raises(ValueError, match="Insufficient"):
        check_working_storage(tmp_path, {"native": tmp_path}, 2)


def test_inode_exhaustion_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Insufficient"):
        check_working_storage(tmp_path, {"native": tmp_path}, 0, minimum_free_inodes=2**63)


def test_write_permission_is_actually_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(**kwargs: object) -> None:
        raise PermissionError("read-only cache")

    monkeypatch.setattr("gemma4_agent.training.storage.tempfile.TemporaryFile", denied)
    with pytest.raises(PermissionError, match="read-only"):
        check_working_storage(tmp_path, {"cache": tmp_path}, 0)


@pytest.mark.parametrize("free", [-1, -1024])
def test_invalid_capacity_is_refused(tmp_path: Path, free: int) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        check_working_storage(tmp_path, {"cache": tmp_path}, free)


def test_ipc_limit_includes_socket_name() -> None:
    directory = Path("/socket-test")
    length = len(str(directory.resolve()).encode())
    assert check_ipc_path(directory, suffix_bytes=107 - length - 1) == 107
    with pytest.raises(ValueError, match="too long"):
        check_ipc_path(directory, suffix_bytes=108 - length - 1)
