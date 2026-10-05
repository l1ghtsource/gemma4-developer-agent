import json
from pathlib import Path

import pytest

from scripts.runtime.runtime_tools import (
    IncompleteAssetError,
    check_gpus,
    require_smoke_task,
    sha256,
    verified_dev_health,
    verified_task_wheels,
    verify_manifest,
    verify_py312_companions,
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


@pytest.mark.parametrize("companion_version", ["3.4.9", "3.5.1"])
def test_native_companion_matches_injector_version_not_later_ignored_cp312_wheel(
    tmp_path: Path, companion_version: str
) -> None:
    original = tmp_path / "data/wheels"
    original.mkdir(parents=True)
    for version, abi in (("3.4.9", "cp313"), ("3.5.1", "cp312")):
        (original / f"charset_normalizer-{version}-{abi}-{abi}-manylinux_2_17_x86_64.whl").touch()
    companions = tmp_path / "third_party/health-py312-wheelhouse"
    companions.mkdir(parents=True)
    wheel = (
        companions / f"charset_normalizer-{companion_version}-cp312-cp312-manylinux_2_17_x86_64.whl"
    )
    wheel.write_bytes(b"synthetic native companion")
    (companions / "download_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"path": wheel.name, "bytes": wheel.stat().st_size, "sha256": sha256(wheel)}
                ]
            }
        )
    )
    if companion_version == "3.5.1":
        with pytest.raises(ValueError, match="injector-selected CP313 versions"):
            verify_py312_companions(tmp_path)
    else:
        verify_py312_companions(tmp_path)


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


def test_task_profile_detects_changed_dependency_bytes(tmp_path: Path) -> None:
    data = tmp_path / "data/tasks.jsonl"
    data.parent.mkdir()
    data.write_text("synthetic dataset\n")
    profiles = tmp_path / "profiles"
    directory = profiles / "dev_task"
    directory.mkdir(parents=True)
    wheel = directory / "package.whl"
    wheel.write_bytes(b"good")
    (profiles / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_sha256": sha256(data),
                "tasks": {"dev_task": {"wheel_hashes": {wheel.name: sha256(wheel)}}},
            }
        )
    )
    selected, fingerprint = verified_task_wheels("dev_task", profiles, tmp_path)
    assert selected == directory
    assert len(fingerprint) == 64
    wheel.write_bytes(b"evil")
    with pytest.raises(ValueError, match="Wheel profile differs"):
        verified_task_wheels("dev_task", profiles, tmp_path)


@pytest.mark.parametrize("protocol", ["dev", "final_holdout"])
def test_active_health_rejects_changed_evidence_and_holdout(tmp_path: Path, protocol: str) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = runtime / "health_manifest.json"
    manifest.write_text(json.dumps({"eval_protocol": protocol, "split_id": "cv_v1"}))
    (runtime / "dev_health.json").write_text(
        json.dumps(
            {
                "health_manifest": "runtime/health_manifest.json",
                "input_hashes": {"runtime/health_manifest.json": sha256(manifest)},
            }
        )
    )
    if protocol == "final_holdout":
        with pytest.raises(ValueError, match="never a holdout"):
            verified_dev_health(tmp_path)
    else:
        verified_dev_health(tmp_path)
        manifest.write_text("changed")
        with pytest.raises(ValueError, match="input changed"):
            verified_dev_health(tmp_path)
