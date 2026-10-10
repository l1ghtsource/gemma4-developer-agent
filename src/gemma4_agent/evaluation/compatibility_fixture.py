import json
import subprocess
import tarfile
from pathlib import Path


def create_fixture(output: Path, *, public_default: bool = False) -> tuple[Path, str]:
    """Build a tiny technical test of model, tools and scorer, outside external317."""
    data = output / "data"
    workspace = output / "repository"
    workspace.mkdir(parents=True, exist_ok=False)
    for name in ("snapshots", "locks"):
        (data / name).mkdir(parents=True)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=workspace, text=True).strip()

    original = (
        "def answer(value=1):\n    return value\n"
        if public_default
        else "def answer():\n    return 1\n"
    )
    fixed = original.replace("value=1", "value=2") if public_default else original.replace("1", "2")
    (workspace / "fixture_value.py").write_text(original)
    (workspace / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "gemma-compat-fixture"\nversion = "0.1.0"\n'
        'requires-python = ">=3.13"\n'
    )
    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Technical fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-q",
        "-m",
        "Base fixture",
    )
    base = git("rev-parse", "HEAD")
    (workspace / "fixture_value.py").write_text(fixed)
    patch = git("diff", "--", "fixture_value.py") + "\n"
    git("checkout", "--", "fixture_value.py")
    test = workspace / "test_compatibility.py"
    test.write_text(
        "from fixture_value import answer\n\ndef test_answer():\n    assert answer() == 2\n"
        + ("    assert answer(9) == 9\n" if public_default else "")
    )
    git("add", "-N", test.name)
    test_patch = git("diff", "--", test.name) + "\n"
    git("reset", "--hard", "-q", "HEAD")
    git("clean", "-fdq")
    iid = "technical_kaggle_compatibility"
    with tarfile.open(data / "snapshots" / (iid + ".tgz"), "w:gz") as archive:
        archive.add(workspace, arcname=".")
    row = {
        "instance_id": iid,
        "repo": "technical/compat-fixture",
        "base_commit": base,
        "problem_statement": (
            (
                "fixture_value.answer(value=1) has the wrong public default. Change the default "
                "to 2, preserving answer(9) == 9 and other explicitly supplied values. "
                if public_default
                else "fixture_value.answer() currently returns 1. Change it to return 2. "
            )
            + "Locate the implementation with a repository search using run_command. "
            "Verify with python -c 'from fixture_value import answer; assert answer() == 2'. "
            "Keep unrelated files unchanged and submit the source patch."
        ),
        "patch": patch,
        "test_patch": test_patch,
        "created_at": "2026-10-08",
        "hints_text": "",
        "FAIL_TO_PASS": ["test_compatibility.py::test_answer"],
        "PASS_TO_PASS": [],
    }
    (data / "tasks.jsonl").write_text(json.dumps(row) + "\n")
    (data / "locks" / (iid + ".txt")).write_text("pytest==8.3.5\n")
    return data, iid
