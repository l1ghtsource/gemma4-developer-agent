import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.runtime.runtime_tools import sha256
from scripts.runtime.serving_overlay import (
    OVERLAY_WHEEL,
    apply_serving_overlay,
    verified_serving_overlay,
)


@pytest.fixture
def wheelhouse(tmp_path: Path) -> Path:
    directory = tmp_path / "third_party/wheelhouse"
    directory.mkdir(parents=True)
    wheel = directory / OVERLAY_WHEEL
    with ZipFile(wheel, "w") as archive:
        archive.writestr("overlay_probe.py", "value = 'child-only'\n")
    (directory / "download_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"path": wheel.name, "bytes": wheel.stat().st_size, "sha256": sha256(wheel)}
                ]
            }
        )
    )
    return tmp_path


def test_overlay_rejects_changed_official_bytes(wheelhouse: Path) -> None:
    wheel, record = verified_serving_overlay(wheelhouse)
    assert record["sha256"] == sha256(wheel)
    wheel.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="frozen wheel"):
        verified_serving_overlay(wheelhouse)


def test_overlay_requires_the_exact_manifest_entry(wheelhouse: Path) -> None:
    manifest = wheelhouse / "third_party/wheelhouse/download_manifest.json"
    manifest.write_text('{"files": []}')
    with pytest.raises(ValueError, match="missing"):
        verified_serving_overlay(wheelhouse)


def test_overlay_applies_to_child_without_mutating_parent_or_base_environment(
    wheelhouse: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/original")
    original = dict(os.environ, CUDA_VISIBLE_DEVICES="7")
    before = dict(original)
    server = SimpleNamespace(build_env=lambda: original)
    wheel, _ = verified_serving_overlay(wheelhouse)
    apply_serving_overlay(server, wheel)
    environment = server.build_env()
    result = subprocess.run(
        [sys.executable, "-c", "import overlay_probe; print(overlay_probe.value)"],
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == "child-only"
    assert original == before
    assert os.environ["PYTHONPATH"] == "/original"
    assert environment["CUDA_VISIBLE_DEVICES"] == "7"
    assert environment["PYTHONPATH"].endswith(os.pathsep + "/original")
