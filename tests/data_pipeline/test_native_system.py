import json
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.models import sha256
from gemma4_agent.data_pipeline.native_environment import native_debian_repository
from gemma4_agent.data_pipeline.native_system import clone_available_debian_repository


def test_corrected_index_only_advertises_verified_available_packages(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    package = source / "present.deb"
    package.write_bytes(b"package")
    (source / "Packages").write_text(
        f"Package: present\nFilename: ./present.deb\nSHA256: {sha256(package.read_bytes())}\n\n"
        "Package: missing\nFilename: ./missing.deb\nSHA256: absent\n\n"
    )
    target = tmp_path / "corrected"
    assert clone_available_debian_repository(source, target) == 1
    assert "missing" not in (target / "Packages").read_text()
    assert (source / "Packages").read_text().count("Package:") == 2
    assert (target / "present.deb").read_bytes() == b"package"
    with pytest.raises(ValueError, match="new directory"):
        clone_available_debian_repository(source, target)


def test_corrupt_cached_system_package_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "bad.deb").write_bytes(b"changed")
    (tmp_path / "Packages").write_text("Package: bad\nFilename: bad.deb\nSHA256: wrong\n\n")
    with pytest.raises(ValueError, match="differs"):
        clone_available_debian_repository(tmp_path, tmp_path / "corrected")


def test_native_system_repository_matches_image(tmp_path: Path) -> None:
    legacy = tmp_path / "bookworm"
    legacy.mkdir()
    (legacy / "Packages").write_text("legacy packages")
    image = "registry/python@sha256:abc"
    (tmp_path / "native-python-images.json").write_text(
        json.dumps([{"version": "3.8.20", "image": image, "debian_repository": str(legacy)}])
    )
    assert native_debian_repository(tmp_path, image, tmp_path / "trixie") == legacy
    with pytest.raises(ValueError, match="matches"):
        native_debian_repository(tmp_path, "registry/python@sha256:other", legacy)


def test_system_preparation_uses_signed_matching_suite_without_upgrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from gemma4_agent.data_pipeline import native_system

    def run(
        image: str,
        proxy: str,
        directory: Path,
        args: list[str],
        *,
        python: bool,
        timeout_seconds: float,
    ):
        assert image == "registry/python@sha256:abc"
        assert python
        assert timeout_seconds == 1800
        assert "--no-upgrade" in args[1]
        assert "--no-install-recommends" in args[1]
        assert (
            "signed-by=/usr/share/keyrings/debian-archive-keyring.gpg"
            in (directory / "sources.list").read_text()
        )
        assert "bookworm-security" in (directory / "sources.list").read_text()
        (directory / "less.deb").write_bytes(b"less")
        (directory / "Packages").write_text("Package: less\n")
        return subprocess.CompletedProcess(args, 0, "signed download", "")

    monkeypatch.setattr(native_system, "isolated_package_command", run)
    native_system.prepare_debian_repository(
        tmp_path, image="registry/python@sha256:abc", suite="bookworm", proxy="http://proxy"
    )
    with pytest.raises(ValueError, match="different native image"):
        native_system.prepare_debian_repository(
            tmp_path, image="registry/python@sha256:other", suite="bookworm", proxy="http://proxy"
        )
    with pytest.raises(ValueError, match="additional system packages"):
        native_system.prepare_debian_repository(
            tmp_path,
            image="registry/python@sha256:abc",
            suite="bookworm",
            proxy="http://proxy",
            packages=["libgl1"],
        )
    (tmp_path / "less.deb").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="assets changed"):
        native_system.prepare_debian_repository(
            tmp_path, image="registry/python@sha256:abc", suite="bookworm", proxy="http://proxy"
        )


def test_native_runtime_overrides_are_included_in_dependency_gate_hash(tmp_path: Path) -> None:
    from gemma4_agent.data_pipeline.native_environment import supplemental_dependencies_hash

    before = supplemental_dependencies_hash(tmp_path, ["owner__repo-1"])
    (tmp_path / "runtime-profiles").mkdir()
    (tmp_path / "runtime-profiles/owner__repo-1.json").write_text('{"memory_gib":6}')
    assert supplemental_dependencies_hash(tmp_path, ["owner__repo-1"]) != before
