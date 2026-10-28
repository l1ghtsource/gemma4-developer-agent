import io
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.task_curation.contracts import sha_file, sha_text
from gemma4_agent.task_curation.repository import RepositoryAccessError, RepositoryView, Snapshot
from gemma4_agent.task_curation.repository_patch import production_overlay
from gemma4_agent.task_curation.repository_tools import dispatch


@pytest.fixture
def archive(tmp_path):
    opened = []

    def make(rows):
        path = tmp_path / f"source-{len(opened)}.tar"
        with tarfile.open(path, "w") as tar:
            for name, value in rows:
                member = tarfile.TarInfo(name)
                if isinstance(value, tuple):
                    member.type = tarfile.SYMTYPE
                    member.linkname = value[0]
                    tar.addfile(member)
                else:
                    data = value.encode() if isinstance(value, str) else value
                    member.size = len(data)
                    tar.addfile(member, io.BytesIO(data))
        snapshot = Snapshot(path, sha_file(path))
        opened.append(snapshot)
        return snapshot

    yield make
    for snapshot in opened:
        snapshot.close()


def test_discover_fixture_read_exact_source_and_do_not_execute(archive):
    source = 'def expected_label():\n    return "ok"\n'
    snapshot = archive(
        [
            ("tests/conftest.py", source),
            ("setup.py", 'raise RuntimeError("DO_NOT_EXECUTE")\n'),
        ]
    )
    view = RepositoryView(snapshot, {}, label="candidate-tests")
    found = view.search_text("expected_label", "", "current", 0)
    assert found["next_cursor"] is None
    assert found["matches"] == [
        {"path": "tests/conftest.py", "offset": 4, "sha256": sha_text(source)}
    ]
    read = view.read_file("tests/conftest.py", "current", 0, 24000)
    assert read["content"] == source
    assert read["sha256"] == sha_text(source)
    assert view.fully_read("current", "tests/conftest.py")
    assert "DO_NOT_EXECUTE" in view.read_file("setup.py", "current", 0, 24000)["content"]


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "a/../../outside"])
def test_unsafe_paths_cannot_escape_snapshot(archive, path):
    snapshot = archive([("source.py", "safe")])
    result = dispatch(RepositoryView(snapshot, {}, label="test"), "read_file", {"path": path})
    assert result["ok"] is False


@pytest.mark.parametrize("rows", [[("../outside", "bad")], [("x.py", "a"), ("./x.py", "b")]])
def test_unsafe_and_duplicate_archive_members_refuse_input(archive, rows):
    with pytest.raises(ValueError, match=r"[Uu]nsafe|Duplicate"):
        archive(rows)


def test_symlink_and_binary_are_visible_but_never_followed_or_silently_hidden(archive):
    view = RepositoryView(
        archive([("link.py", ("/etc/passwd",)), ("data.bin", b"\xff")]), {}, label="test"
    )
    assert {f["path"] for f in view.list_files("", 0)["files"]} == {"link.py", "data.bin"}
    for path in ("link.py", "data.bin"):
        assert dispatch(view, "read_file", {"path": path})["ok"] is False
    searched = view.search_text("anything", "", "current", 0)
    assert len(searched["unavailable"]) == 2
    assert searched["matches"] == []


def test_paginated_listing_search_and_unicode_reads_have_explicit_continuations(archive):
    text = "αβ\r\n" * 50
    view = RepositoryView(archive([(f"p{i:03d}.py", text) for i in range(205)]), {}, label="test")
    first = view.list_files("", 0)
    assert first["total"] == 205
    assert first["next_cursor"] == 100
    assert len(view.list_files("", 200)["files"]) == 5
    search = view.search_text("αβ", "", "current", 0)
    assert len(search["matches"]) == 50
    assert search["next_cursor"] == 50
    assert view.search_text("absent", "", "current", 0)["next_cursor"] == 200
    assert view.search_text("absent", "", "current", 200)["next_cursor"] is None
    parts = [view.read_file("p000.py", "current", n, 7)["content"] for n in range(0, len(text), 7)]
    assert "".join(parts) == text
    assert view.fully_read("current", "p000.py")
    assert not view.fully_read("base", "p000.py")


def test_read_coverage_does_not_treat_overlapping_pages_as_complete(archive):
    view = RepositoryView(archive([("x.py", "0123456789")]), {}, label="test")
    view.read_file("x.py", "current", 0, 4)
    view.read_file("x.py", "current", 3, 3)
    view.read_file("x.py", "current", 8, 2)
    assert not view.fully_read("current", "x.py")
    view.read_file("x.py", "current", 6, 2)
    assert view.fully_read("current", "x.py")


def test_gold_is_unavailable_to_test_view_and_candidate_tests_hidden_from_reference(archive):
    snapshot = archive([("app.py", "BASE"), ("tests/conftest.py", "BASE_FIXTURE")])
    tests = RepositoryView(snapshot, {"tests/test_app.py": "CANDIDATE"}, label="candidate-tests")
    reference = RepositoryView(
        snapshot,
        {"app.py": "GOLD_SECRET", "new.py": "NEW_GOLD"},
        label="reference",
        hidden={"tests/test_app.py"},
        hide_tests=True,
    )
    assert tests.text("app.py", "current") == "BASE"
    assert tests.search_text("GOLD", "", "current", 0)["matches"] == []
    assert dispatch(tests, "read_file", {"path": "new.py"})["ok"] is False
    assert reference.text("app.py", "current") == "GOLD_SECRET"
    assert reference.text("app.py", "base") == "BASE"
    assert reference.paths() == ["app.py", "new.py"]
    assert dispatch(reference, "read_file", {"path": "tests/conftest.py"})["ok"] is False


def test_deleted_and_renamed_production_files_have_distinct_base_and_current_views(archive):
    snapshot = archive([("old.py", "before\n"), ("gone.py", "gone\n")])
    patch = "--- a/old.py\n+++ b/new.py\n@@ -1 +1 @@\n-before\n+after\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-gone\n"
    overlay = production_overlay(patch, snapshot)
    assert overlay == {"old.py": None, "new.py": "after\n", "gone.py": None}
    view = RepositoryView(snapshot, overlay, label="reference")
    assert view.paths() == ["new.py"]
    assert view.paths("base") == ["gone.py", "old.py"]
    assert view.text("old.py", "base") == "before\n"
    with pytest.raises(RepositoryAccessError, match="deleted"):
        view.text("old.py", "current")


def test_reference_patch_must_match_source_exactly(archive):
    snapshot = archive([("app.py", "actual\n")])
    with pytest.raises(RepositoryAccessError, match="differs"):
        production_overlay("--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-wrong\n+new\n", snapshot)


def test_zero_context_insertion_and_unterminated_reference_bytes(archive):
    snapshot = archive([("app.py", "first\nlast")])
    patch = "--- a/app.py\n+++ b/app.py\n@@ -1,0 +2 @@\n+inserted\n"
    assert production_overlay(patch, snapshot) == {"app.py": "first\ninserted\nlast"}
    patch = "--- a/app.py\n+++ b/app.py\n@@ -2 +2 @@\n-last\n\\ No newline at end of file\n+changed\n\\ No newline at end of file\n"
    assert production_overlay(patch, snapshot) == {"app.py": "first\nchanged"}


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("run_command", {"command": "touch no"}),
        ("read_file", {"path": "x", "offset": -1}),
        ("read_file", {"path": "x", "limit": 24001}),
        ("search_text", {"query": ""}),
    ],
)
def test_bad_tools_are_observations_not_executed_actions(archive, tool, args):
    view = RepositoryView(archive([("x", "source")]), {}, label="test")
    assert dispatch(view, tool, args)["ok"] is False
    assert not view.reads


def test_snapshot_hash_is_checked_before_source_access(tmp_path: Path):
    path = tmp_path / "bad.tar"
    path.write_bytes(b"not a tar")
    with pytest.raises(RepositoryAccessError, match="hash"):
        Snapshot(path, "0" * 64)
