import ast
import copy
import inspect
import tarfile
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.sandbox import (
    NativeSandbox,
    preserve_safe_original_symlink,
    snapshot_extraction_source,
)


def symbolic_link(name: str, target: str) -> tarfile.TarInfo:
    member = tarfile.TarInfo(name)
    member.type = tarfile.SYMTYPE
    member.linkname = target
    member.uid = 123
    member.gid = 456
    member.uname = "original-owner"
    member.gname = "original-group"
    member.mode = 0o777
    return member


@pytest.mark.parametrize("target", ["../target/", ".././target", "../target//"])
def test_safe_original_relative_symlink_text_survives_without_bypassing_data_filter(
    tmp_path: Path, target: str
) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "target").mkdir()
    member = symbolic_link("nested/link", target)
    original = copy.copy(member)
    filtered = preserve_safe_original_symlink(member, str(tmp_path))
    assert filtered is not None
    assert filtered.linkname == target
    assert filtered.uid is filtered.gid is filtered.uname is filtered.gname is None
    assert filtered.mode is None
    assert member.linkname == original.linkname
    assert member.uid == original.uid == 123


@pytest.mark.parametrize("target", ["/absolute/target", "../../outside/"])
def test_absolute_or_escaping_original_targets_refuse(tmp_path: Path, target: str) -> None:
    member = symbolic_link("link", target)
    with pytest.raises(tarfile.FilterError, match=r"absolute|outside"):
        preserve_safe_original_symlink(member, str(tmp_path))


def test_existing_parent_symlink_outside_destination_cannot_redirect_an_extracted_link(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "parent").symlink_to(outside, target_is_directory=True)
    with pytest.raises(tarfile.FilterError, match="outside"):
        preserve_safe_original_symlink(symbolic_link("parent/link", "target/"), str(root))


def test_existing_safe_parent_symlink_preserves_original_target(tmp_path: Path) -> None:
    (tmp_path / "actual").mkdir()
    (tmp_path / "target").mkdir()
    (tmp_path / "parent").symlink_to("actual", target_is_directory=True)
    filtered = preserve_safe_original_symlink(
        symbolic_link("parent/link", "../target/"), str(tmp_path)
    )
    assert filtered is not None
    assert filtered.linkname == "../target/"


@pytest.mark.parametrize("original", ["/absolute/target", "../outside", "pivot/../inside"])
def test_original_target_is_checked_even_if_standard_filter_returns_a_normalized_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, original: str
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside" / "nested"
    outside.mkdir(parents=True)
    (root / "pivot").symlink_to(outside, target_is_directory=True)
    calls = []

    def normalized_copy(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo:
        calls.append((member, destination))
        filtered = copy.copy(member)
        filtered.linkname = "normalized-safe-target"
        return filtered

    monkeypatch.setattr(tarfile, "data_filter", normalized_copy)
    member = symbolic_link("link", original)
    with pytest.raises(tarfile.FilterError, match=r"absolute|outside"):
        preserve_safe_original_symlink(member, str(root))
    assert len(calls) == 1
    assert member.linkname == original


def test_non_symlink_hardlink_keeps_the_standard_data_filter_result(tmp_path: Path) -> None:
    member = symbolic_link("link", "target/")
    member.type = tarfile.LNKTYPE
    standard = tarfile.data_filter(member, str(tmp_path))
    preserved = preserve_safe_original_symlink(member, str(tmp_path))
    assert preserved is not None
    assert standard is not None
    assert preserved.linkname == standard.linkname


def test_default_bootstrap_is_byte_unchanged_and_opt_in_source_embeds_the_tested_filter() -> None:
    expected = "import tarfile; a=tarfile.open('/tmp/snapshot.tgz'); a.extractall('/workspace',filter='data')"
    assert snapshot_extraction_source() == expected
    assert NativeSandbox("unix:///unused", "owner").extraction_profile == "data_v1"
    source = snapshot_extraction_source("preserve_safe_original_symlinks_v1")
    assert inspect.getsource(preserve_safe_original_symlink) in source
    assert "filter=preserve_safe_original_symlink" in source
    assert "git reset" not in source
    ast.parse(source)


@pytest.mark.parametrize("profile", ["unknown", None, False])
def test_unknown_profiles_cannot_select_an_implicit_extraction_fallback(profile: Any) -> None:
    with pytest.raises(ValueError, match="Unsupported snapshot extraction profile"):
        snapshot_extraction_source(profile)
