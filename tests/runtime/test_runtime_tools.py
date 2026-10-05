import json
from pathlib import Path

import pytest

from scripts.runtime.runtime_tools import (
    IncompleteAssetError,
    check_gpus,
    require_smoke_task,
    sha256,
    verify_manifest,
)


def test_manifest_detects_same_size_corruption(tmp_path: Path) -> None:
    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"good")
    (tmp_path / "download_manifest.json").write_text(
        json.dumps({"files": [{"path": asset.name, "bytes": 4, "sha256": sha256(asset)}]})
    )
    verify_manifest(tmp_path)
    asset.write_bytes(b"evil")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_manifest(tmp_path)


def test_manifest_distinguishes_pending_copy_from_corruption(tmp_path: Path) -> None:
    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"good")
    (tmp_path / "download_manifest.json").write_text(
        json.dumps({"files": [{"path": asset.name, "bytes": 4, "sha256": sha256(asset)}]})
    )
    asset.write_bytes(b"bad")
    with pytest.raises(IncompleteAssetError):
        verify_manifest(tmp_path)
    asset.write_bytes(b"evil")
    with pytest.raises(ValueError, match="hash mismatch") as error:
        verify_manifest(tmp_path)
    assert not isinstance(error.value, IncompleteAssetError)


@pytest.mark.parametrize("task_id", ["fastapi_15661", "unknown", "../requests_6589"])
def test_smoke_rejects_non_development_tasks(task_id: str) -> None:
    with pytest.raises(ValueError, match="outside frozen dev smoke"):
        require_smoke_task(task_id)


def test_smoke_accepts_frozen_development_task() -> None:
    require_smoke_task("requests_6589")


def test_gpu_guard_rejects_occupied_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(
        "scripts.runtime.runtime_tools.checked_output",
        lambda *args: "0, 4000, 143771\n1, 4, 143771",
    )
    with pytest.raises(ValueError, match="occupied"):
        check_gpus(2)
