import zipfile
from pathlib import Path

from gemma4_agent.data_pipeline.package_cache import partition_source_lock, retain_source_wheels


def wheel(path: Path, *, python: str = ">=3.8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "cached-1.0.dist-info/METADATA",
            f"Name: cached\nVersion: 1.0\nRequires-Python: {python}\n",
        )


def test_interrupted_source_build_reuses_only_compatible_frozen_registry_requirements(
    tmp_path: Path,
) -> None:
    wheel(tmp_path / "built/cached-1.0-py3-none-any.whl")
    retain_source_wheels(tmp_path)
    (tmp_path / "source.lock").write_text("cached==1.0\nmissing==2.0\n")
    assert partition_source_lock(tmp_path) == 1
    assert (tmp_path / "built/cached-1.0-py3-none-any.whl").exists()
    assert (tmp_path / "remaining.lock").read_text() == "missing==2.0\n"


def test_source_url_does_not_reuse_an_unbound_wheel(tmp_path: Path) -> None:
    wheel(tmp_path / "built/cached-1.0-py3-none-any.whl")
    retain_source_wheels(tmp_path)
    declaration = "cached @ git+https://github.com/owner/pkg.git@fixed"
    (tmp_path / "source.lock").write_text(declaration + "\n")
    assert partition_source_lock(tmp_path) == 1
    assert (tmp_path / "remaining.lock").read_text().strip() == declaration


def test_wrong_version_python_or_platform_cannot_satisfy_lock(tmp_path: Path) -> None:
    wheel(tmp_path / "built/cached-1.0-py3-none-any.whl", python=">=99")
    wheel(tmp_path / "built/cached-1.0-cp313-cp313-win_amd64.whl")
    retain_source_wheels(tmp_path)
    (tmp_path / "source.lock").write_text("cached==1.0\n")
    assert partition_source_lock(tmp_path) == 1
    wheel(tmp_path / "partial-wheels/cached-1.0-py3-none-any.whl")
    (tmp_path / "source.lock").write_text("cached==2.0\n")
    assert partition_source_lock(tmp_path) == 1


def test_unpinned_requirement_does_not_choose_arbitrary_cached_version(tmp_path: Path) -> None:
    wheel(tmp_path / "built/cached-1.0-py3-none-any.whl")
    retain_source_wheels(tmp_path)
    (tmp_path / "source.lock").write_text("cached>=1.0\n")
    assert partition_source_lock(tmp_path) == 1
