import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.image_archive_store import compact_image_archive, shared_pointer
from gemma4_agent.trajectories.contracts import digest
from gemma4_agent.trajectories.sandbox import NativeSandbox, pinned_oci_identity


@pytest.fixture
def image_archive(tmp_path: Path) -> tuple[Path, str, str]:
    config = b'{"architecture":"amd64","os":"linux"}'
    config_digest = "sha256:" + hashlib.sha256(config).hexdigest()
    manifest = json.dumps({"schemaVersion": 2, "config": {"digest": config_digest}}).encode()
    manifest_digest = "sha256:" + hashlib.sha256(manifest).hexdigest()
    files = {
        "index.json": json.dumps({"manifests": [{"digest": manifest_digest}]}).encode(),
        "blobs/sha256/" + manifest_digest.removeprefix("sha256:"): manifest,
        "blobs/sha256/" + config_digest.removeprefix("sha256:"): config,
    }
    path = tmp_path / "image.tar.gz"
    with tarfile.open(path, "w:gz", compresslevel=1) as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return path, config_digest, manifest_digest


def test_manifest_identity_must_bind_the_original_config(image_archive) -> None:
    path, config_digest, manifest_digest = image_archive
    assert pinned_oci_identity(path, config_digest) == manifest_digest
    with pytest.raises(ValueError, match="original image config"):
        pinned_oci_identity(path, "sha256:" + "0" * 64)


def test_containerd_uses_bound_manifest_without_accepting_an_arbitrary_tag(
    image_archive, tmp_path, monkeypatch
) -> None:
    path, config_digest, manifest_digest = image_archive
    (tmp_path / "image-archive.json").write_text(
        json.dumps({"image_id": config_digest, "path": str(path), "sha256": digest(path)})
    )
    calls = []

    def docker(self, *args, timeout=900):
        calls.append(args)
        code = int(args[:2] == ("image", "inspect") and args[2] != manifest_digest)
        return subprocess.CompletedProcess(args, code, "", "")

    monkeypatch.setattr(NativeSandbox, "docker", docker)
    sandbox = NativeSandbox("unix:///fake.sock", "test")
    assert sandbox.image(tmp_path) == "gemma4-teacher:" + config_digest.split(":")[1][:24]
    assert calls[-1][0:2] == ("tag", manifest_digest)
    assert not any(call[0] == "load" for call in calls)


def test_wrong_archive_cannot_supply_a_fallback_identity(image_archive, tmp_path, monkeypatch):
    path, config_digest, _ = image_archive
    (tmp_path / "image-archive.json").write_text(
        json.dumps({"image_id": config_digest, "path": str(path), "sha256": "0" * 64})
    )
    monkeypatch.setattr(
        NativeSandbox, "docker", lambda *args, **kwargs: subprocess.CompletedProcess([], 1, "", "")
    )
    with pytest.raises(ValueError, match="archive changed"):
        NativeSandbox("unix:///fake.sock", "test").image(tmp_path)


def test_shared_archive_loads_original_image_and_releases_restore(
    image_archive, tmp_path, monkeypatch
):
    path, config_digest, _manifest_digest = image_archive
    expected = digest(path)
    compact_image_archive(path, tmp_path / "store")
    assert shared_pointer(path).exists()
    (tmp_path / "image-archive.json").write_text(
        json.dumps({"image_id": config_digest, "path": str(path), "sha256": expected})
    )
    loaded = []

    def docker(self, *args, timeout=900):
        if args[0] == "load":
            restored = Path(args[2])
            assert digest(restored) == expected
            loaded.append(restored)
        code = int(args[:2] == ("image", "inspect") and (args[2] == config_digest or not loaded))
        return subprocess.CompletedProcess(args, code, "", "")

    monkeypatch.setattr(NativeSandbox, "docker", docker)
    assert NativeSandbox("unix:///fake.sock", "test").image(tmp_path).startswith("gemma4-teacher:")
    assert len(loaded) == 1
    assert not loaded[0].exists()
    assert not path.exists()
