from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.quality import (
    Quarantine,
    historical_problem,
    issue_links,
    split_patch,
)


def diff_file(path: str) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.mark.parametrize("path", ["tests/test_x.py", "package/test_x.py", "package/x_test.py"])
def test_split_keeps_withheld_tests_separate(path: str) -> None:
    parts = split_patch(diff_file("src/package.py") + diff_file(path), max_files=4, max_lines=10)
    assert parts.production_paths == ["src/package.py"]
    assert parts.test_paths == [path]
    assert path not in parts.production


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "tests/conftest.py",
        "data/fixture.json",
        "../escape.py",
        "sitecustomize.py",
    ],
)
def test_unsupported_or_protected_changes_quarantined(path: str) -> None:
    with pytest.raises(Quarantine):
        split_patch(
            diff_file("package.py") + diff_file("tests/test_x.py") + diff_file(path),
            max_files=5,
            max_lines=20,
        )


def test_pr_references_are_not_implicitly_original_issues() -> None:
    assert issue_links(
        "Follow-up to #5. Fixes #7. Closes https://github.com/o/r/issues/8", "o/r"
    ) == [7, 8]
    assert issue_links("Fixes https://github.com/other/r/issues/8", "o/r") == []


@pytest.mark.parametrize(
    ("edited", "created"),
    [("2026-02-03T00:00:00Z", "2026-01-01T00:00:00Z"), (None, "2026-02-03T00:00:00Z")],
)
def test_future_issue_versions_rejected(edited: str | None, created: str) -> None:
    with pytest.raises(Quarantine):
        historical_problem(
            [
                {
                    "title": "Bug",
                    "body": "Expected and actual values differ.",
                    "createdAt": created,
                    "lastEditedAt": edited,
                }
            ],
            "2026-02-01T00:00:00Z",
            40,
        )


def test_title_restored_before_fix_and_future_comments_unused() -> None:
    issue = {
        "title": "Fix disclosed",
        "body": "Expected output differs from actual output.",
        "createdAt": "2026-01-01T00:00:00Z",
        "lastEditedAt": None,
        "renames": [{"createdAt": "2026-02-03T00:00:00Z", "previousTitle": "Original bug"}],
        "comments": [{"body": "The solution is ..."}],
    }
    text = historical_problem([issue], "2026-02-01T00:00:00Z", 40)
    assert text.startswith("Original bug")
    assert "solution" not in text


def test_new_patch_file_can_be_parsed() -> None:
    diff = "diff --git a/tests/test_x.py b/tests/test_x.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_x.py\n@@ -0,0 +1 @@\n+assert True\n"
    assert split_patch(diff_file("package.py") + diff, max_files=3, max_lines=5).test_paths == [
        "tests/test_x.py"
    ]


def test_zip_compatible_deterministic_archive(tmp_path: Path) -> None:
    from gemma4_agent.data_pipeline.snapshot import deterministic_archive

    source = tmp_path / "source"
    source.mkdir()
    (source / "LICENSE").write_text("MIT")
    first, second = tmp_path / "first.tgz", tmp_path / "second.tgz"
    deterministic_archive(source, first)
    deterministic_archive(source, second)
    assert first.read_bytes() == second.read_bytes()
    import tarfile

    with tarfile.open(first) as archive:
        assert all(member.mtime >= 315532800 for member in archive.getmembers())
