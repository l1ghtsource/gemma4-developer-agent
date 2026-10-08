import subprocess
from pathlib import Path

import pytest

from gemma4_agent.harnesses.assets.repair_helper import (
    replace,
    repository_path,
    review,
    search,
    view,
)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    (tmp_path / "source.py").write_text("def target():\n    return 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_source.py").write_text("def test_target():\n    assert True\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    return tmp_path


def test_ambiguous_fuzzy_and_invalid_syntax_edits_do_not_change_source(repository: Path) -> None:
    path = repository / "source.py"
    original = path.read_bytes()
    suggested = replace(repository, "source.py", "return 2", "return 3")
    assert suggested["changed"] is False
    assert suggested["candidate_lines"][0]["line"] == 2
    assert path.read_bytes() == original
    rejected = replace(repository, "source.py", "return 1", "return (")
    assert rejected["changed"] is False
    assert path.read_bytes() == original
    assert replace(repository, "source.py", "return 1", "return 2")["changed"] is True
    assert review(repository)["syntax_errors"] == []


def test_bounded_search_and_numbered_window_use_only_repository_files(repository: Path) -> None:
    report = search(repository, ["target"])
    assert {r["path"] for r in report["matches"]} == {"source.py", "tests/test_source.py"}
    assert view(repository, "source.py", 2, 200)["excerpt"] == "2:     return 1"
    with pytest.raises(ValueError, match="escapes"):
        repository_path(repository, "../external.py")


def test_whitespace_errors_and_staged_changes_remain_visible(repository: Path) -> None:
    (repository / "source.py").write_text("def target():\n    return 2   \n")
    subprocess.run(["git", "add", "source.py"], cwd=repository, check=True)
    report = review(repository)
    assert report["changed_files"] == ["source.py"]
    assert report["diff_check_exit_code"] != 0
