import json
import subprocess
import tarfile
from pathlib import Path


def create_fixture(
    output: Path,
    *,
    public_default: bool = False,
    public_callers: bool = False,
    public_contracts: bool = False,
) -> tuple[Path, str]:
    """Build a tiny technical test of model, tools and scorer, outside external317."""
    if sum((public_default, public_callers, public_contracts)) > 1:
        raise ValueError("Technical fixture profiles are mutually exclusive")
    public_default = public_default or public_contracts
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
    if public_callers:
        original = "def answer(value, *, legacy=False):\n    return value\n"
        fixed = "def answer(value):\n    return value\n"
        (workspace / "fixture_caller.py").write_text(
            "from fixture_value import answer\n\ndef public_answer(value=2):\n"
            "    return answer(value, legacy=True)\n"
        )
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
    if public_callers:
        (workspace / "fixture_caller.py").write_text(
            "from fixture_value import answer\n\ndef public_answer(value=2):\n"
            "    return answer(value)\n"
        )
    patch = git("diff", "--", "*.py") + "\n"
    git("checkout", "--", "*.py")
    test = workspace / "test_compatibility.py"
    test.write_text(
        "from fixture_value import answer\n\ndef test_answer():\n    assert answer() == 2\n"
        + ("    assert answer(9) == 9\n" if public_default else "")
    )
    if public_callers:
        test.write_text(
            "import inspect\nimport pytest\nfrom fixture_value import answer\n"
            "from fixture_caller import public_answer\n\n"
            "def test_answer():\n    assert 'legacy' not in inspect.signature(answer).parameters\n"
            "    assert answer(9) == 9\n"
            "    with pytest.raises(TypeError):\n        answer(9, legacy=True)\n\n"
            "def test_retained_public_caller():\n    assert public_answer() == 2\n"
            "    assert public_answer(9) == 9\n"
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
    if public_contracts:
        row["problem_statement"] += (
            " For this technical tool-dispatch check, if your packaged contract-tools "
            "skill is available, load it before source work. If it provides scripts/context.py, "
            "execute that script with args=['fixture_value.py','answer'] before editing. "
            "If it provides scripts/edit.py, replace 'def answer(value=1):' with "
            "'def answer(value=2):' through that script. If it provides scripts/probe.py, "
            "execute it after editing with --code containing the same public assertions "
            "answer() == 2 and answer(9) == 9. Use ordinary tools for operations without "
            "a packaged script. These dispatch requirements apply only to this technical "
            "fixture and do not establish adoption or quality on repository issues."
        )
    if public_callers:
        row.update(
            problem_statement=(
                "Remove the obsolete keyword-only legacy parameter from fixture_value.answer. "
                "The function must still return its supplied value; supplying legacy must raise "
                "TypeError. Preserve fixture_caller.public_answer() == 2 and "
                "public_answer(9) == 9. Do not change its default or unrelated source. "
                "Locate the implementation with run_command. For this technical dispatch check, "
                "if your packaged contract-tools skill provides scripts/callers.py, first edit "
                "only answer's signature, execute that script with args=[], then inspect and "
                "correct the reported source caller, and execute the audit once again. "
                "Do not repair the caller before the first audit. This ordering is a technical "
                "tool check, not a general repair requirement. Verify the public entry with "
                "python -c 'from fixture_caller import public_answer; assert public_answer() "
                "== 2; assert public_answer(9) == 9'. Submit the implementation patch."
            ),
            PASS_TO_PASS=["test_compatibility.py::test_retained_public_caller"],
        )
    (data / "tasks.jsonl").write_text(json.dumps(row) + "\n")
    (data / "locks" / (iid + ".txt")).write_text("pytest==8.3.5\n")
    return data, iid
