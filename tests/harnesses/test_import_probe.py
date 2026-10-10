import subprocess
from pathlib import Path

import pytest

from gemma4_agent.harnesses.assets.import_probe import paired_import_check, paired_import_probe


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "api.py").write_text("def answer(value=1):\n    return value\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "api.py").write_text("def answer(value=2):\n    return value\n")
    return tmp_path


def test_real_assertion_transition_uses_separate_base_and_current_imports(repository: Path) -> None:
    check = repository / "probe.py"
    check.write_text("from api import answer\nassert answer() == 2\nassert answer(9) == 9\n")
    before = (repository / "api.py").read_bytes()
    result = paired_import_probe(repository, check)
    assert result["status"] == "observed_assertion_transition"
    assert result["base"]["exception_type"] == "AssertionError"
    assert result["patched"]["exception_type"] is None
    assert (repository / "api.py").read_bytes() == before
    assert result["changed_source_mutated_by_probe"] is False


@pytest.mark.parametrize(
    "script",
    [
        "assert True\n",
        "from missing import answer\nassert answer() == 2\n",
        "from api import answer\nassert answer(9) == 9\n",
        "from api import answer\nassert answer() == 100\n",
    ],
)
def test_non_discriminating_or_broken_probe_is_never_a_validation_pass(
    repository: Path, script: str
) -> None:
    check = repository / "probe.py"
    check.write_text(script)
    result = paired_import_probe(repository, check)
    assert result["status"] == "inconclusive"


def test_print_only_and_untracked_new_source_are_not_valid_baseline_comparisons(
    repository: Path,
) -> None:
    check = repository / "probe.py"
    check.write_text("print('PASS')\n")
    with pytest.raises(ValueError, match="assertion"):
        paired_import_probe(repository, check)
    check.write_text("from api import answer\nassert answer() == 2\n")
    subprocess.run(["git", "add", "-N", "probe.py"], cwd=repository, check=True)
    result = paired_import_probe(repository, check)
    assert result["status"] == "unsupported"


def test_timeout_does_not_change_the_actual_patch(repository: Path) -> None:
    check = repository / "probe.py"
    check.write_text("from api import answer\nwhile True: pass\nassert answer() == 2\n")
    before = (repository / "api.py").read_bytes()
    result = paired_import_probe(repository, check, timeout=0.2)
    assert result["status"] == "inconclusive"
    assert result["base"]["exception_type"] == "Timeout"
    assert (repository / "api.py").read_bytes() == before


def test_added_protected_scaffold_does_not_block_real_implementation_comparison(
    repository: Path,
) -> None:
    scaffold = repository / "conftest.py"
    scaffold.write_text("# Existing evaluator scaffold; never edit or substitute it.\n")
    subprocess.run(["git", "add", "-N", "conftest.py"], cwd=repository, check=True)
    before = scaffold.read_bytes()
    result = paired_import_check(repository, "from api import answer\nassert answer() == 2\n")
    assert result["status"] == "observed_assertion_transition"
    assert scaffold.read_bytes() == before
    assert all("conftest.py" not in p for p in result["base"]["loaded_changed_python"])
