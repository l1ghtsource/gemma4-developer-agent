from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.junit import acceptance, parse_junit
from gemma4_agent.data_pipeline.models import StageResult


def test_verified_transition_and_existing_regression_guard(stages: list[StageResult]) -> None:
    assert acceptance(stages, 2) == ([], ["new"], ["old"])


@pytest.mark.parametrize(
    ("condition", "reason"),
    [
        ("error", "test_only_collection_or_runtime_error"),
        ("empty", "test_only_empty_tests"),
        ("flaky", "test_only_unstable_repeats"),
        ("gold_fail", "gold_suite_not_clean"),
        ("removed", "existing_pass_to_pass_regression_or_removal"),
        ("skip", "new_required_test_skipped"),
        ("exit2", "baseline_not_functional_pytest_failure"),
    ],
)
def test_false_positive_paths_rejected(
    stages: list[StageResult], condition: str, reason: str
) -> None:
    for row in stages:
        if condition == "error" and row.stage == "test_only":
            row.tests["new"] = "error"
        if condition == "empty" and row.stage == "test_only":
            row.tests = {}
        if condition == "flaky" and row.stage == "test_only" and row.repeat == 1:
            row.tests["new"] = "pass"
        if condition == "gold_fail" and row.stage == "gold":
            row.tests["new"] = "fail"
        if condition == "removed" and row.stage == "gold":
            row.tests.pop("old")
        if condition == "skip" and row.stage == "gold":
            row.tests["new"] = "skip"
        if condition == "exit2" and row.stage == "test_only":
            row.exit_code = 2
    assert reason in acceptance(stages, 2)[0]


def test_missing_repeat_rejected(stages: list[StageResult]) -> None:
    assert acceptance(stages[:-1], 2)[0] == ["incomplete_stages"]


@pytest.mark.parametrize(
    "xml", ["<testsuites/>", '<testsuite><testcase name="x"/><testcase name="x"/></testsuite>']
)
def test_empty_or_ambiguous_junit_rejected(tmp_path: Path, xml: str) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(xml)
    with pytest.raises(ValueError, match="JUnit"):
        parse_junit(path)


def test_junit_preserves_parameterized_test_identity(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuite><testcase file="tests/test_x.py" classname="tests.test_x" name="test_x[a b]"/></testsuite>'
    )
    assert parse_junit(path) == {"tests/test_x.py::tests.test_x::test_x[a b]": "pass"}


def test_stage_uses_declared_paths_without_repository_addopts(tmp_path, monkeypatch) -> None:
    import subprocess
    import tarfile
    from pathlib import Path

    from gemma4_agent.data_pipeline import stage

    source = tmp_path / "input"
    source.mkdir()
    with tarfile.open(source / "snapshot.tgz", "w:gz"):
        pass
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(
        stage, "Path", lambda value: workspace if value == "/workspace" else Path(value)
    )
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(stage.subprocess, "run", run)
    assert (
        stage.run_stage(
            source,
            tmp_path / "output",
            "base",
            ["tests/test_changed.py"],
            base_pytest_args=["tests/test_existing.py"],
        )
        == 0
    )
    assert "tests/test_existing.py" in commands[0]
    assert "tests/test_changed.py" not in commands[0]
    assert "addopts=" in commands[0]
    basedir = Path(commands[0][commands[0].index("--basetemp") + 1])
    assert basedir.parent == workspace
    assert basedir.is_dir()
