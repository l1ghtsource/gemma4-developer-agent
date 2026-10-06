from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.junit import parse_junit
from gemma4_agent.data_pipeline.quality import Quarantine, historical_problem


@pytest.mark.parametrize(
    "body", ["### Suggested fix\nUse this code replacement.", "```diff\n- old\n+ fixed\n```"]
)
def test_original_issue_with_explicit_solution_is_rejected(body: str) -> None:
    with pytest.raises(Quarantine, match="solution_bearing_issue"):
        historical_problem(
            [
                {
                    "title": "Bug",
                    "body": body,
                    "createdAt": "2026-01-01T00:00:00Z",
                    "lastEditedAt": None,
                }
            ],
            "2026-02-01T00:00:00Z",
            40,
        )


def test_inline_missing_dependency_is_not_a_functional_failure(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuite tests="1"><testcase name="x"><failure message="ModuleNotFoundError: missing"/></testcase></testsuite>'
    )
    assert parse_junit(path) == {"::::x": "error"}


def test_junit_counter_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text('<testsuite tests="100"><testcase name="x"/></testsuite>')
    with pytest.raises(ValueError, match="counters"):
        parse_junit(path)
