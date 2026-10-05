import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts.runtime.runtime_tools import sha256
from scripts.validation.gold_health import (
    command_record,
    development_ids,
    health_ids,
    health_outcome,
    junit_counts,
)


def test_command_capture_accepts_official_dataclass_contract() -> None:
    @dataclass
    class Result:
        exit_code: int = 0
        stdout: str = "1 passed"
        stderr: str = ""
        status: str = "ok"
        duration_seconds: float = 0.25

    result = Result()
    assert command_record(result) == {
        "exit_code": 0,
        "stdout": "1 passed",
        "stderr": "",
        "status": "ok",
        "duration_seconds": 0.25,
    }


@pytest.fixture
def frozen_health_data(tmp_path: Path) -> Path:
    split = tmp_path / "experiments/_splits/cv_v1"
    split.mkdir(parents=True)
    data = tmp_path / "data/tasks.jsonl"
    data.parent.mkdir()
    data.write_text(
        '{"instance_id": "dev_task"}\n{"instance_id": "held_out"}\n{"instance_id": "final_task"}\n'
    )
    for name in ("dev_ids.txt", "smoke_ids.txt"):
        (split / name).write_text("dev_task\n")
    (split / "selection_ids.txt").write_text("held_out\n")
    (split / "final_holdout_ids.txt").write_text("final_task\n")
    (split / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_sha256": sha256(data),
                "files_sha256": {
                    name: sha256(split / name)
                    for name in (
                        "dev_ids.txt",
                        "smoke_ids.txt",
                        "selection_ids.txt",
                        "final_holdout_ids.txt",
                    )
                },
            }
        )
    )
    return tmp_path


def test_all_health_requires_authorization_and_an_exhaustive_frozen_cover(
    frozen_health_data: Path,
) -> None:
    with pytest.raises(ValueError, match="authorization"):
        health_ids("gold_all", [], frozen_health_data)
    assert health_ids("gold_all", [], frozen_health_data, allow_heldout_health=True) == [
        "dev_task",
        "final_task",
        "held_out",
    ]
    with pytest.raises(ValueError, match="complete disjoint"):
        health_ids("gold_all", ["final_task"], frozen_health_data, allow_heldout_health=True)


@pytest.mark.parametrize("ids", [["held_out"], ["dev_task", "dev_task"]])
def test_health_denies_held_out_or_duplicate_ids(frozen_health_data: Path, ids: list[str]) -> None:
    with pytest.raises(ValueError, match=r"outside|duplicated"):
        development_ids("dev", ids, frozen_health_data)


def test_health_checks_frozen_inputs_before_labels(frozen_health_data: Path) -> None:
    assert development_ids("dev", [], frozen_health_data) == ["dev_task"]
    (frozen_health_data / "experiments/_splits/cv_v1/dev_ids.txt").write_text("held_out\n")
    with pytest.raises(ValueError, match="Frozen IDs changed"):
        development_ids("dev", [], frozen_health_data)


@pytest.mark.parametrize(
    ("element", "expected"),
    [("", "passed"), ("<failure/>", "failures"), ("<error/>", "errors"), ("<skipped/>", "skipped")],
)
def test_health_uses_testcases_instead_of_claimed_totals(
    tmp_path: Path, element: str, expected: str
) -> None:
    xml = tmp_path / "junit.xml"
    xml.write_text(
        f'<testsuite tests="999"><testcase name="test_behavior">{element}</testcase></testsuite>'
    )
    counts = junit_counts(xml)
    assert counts["tests"] == 1
    assert counts[expected] == 1


@pytest.mark.parametrize(
    ("base_resolved", "failures", "errors", "reason"),
    [
        (False, 1, 0, "functional_fail_to_pass"),
        (True, 0, 0, "base_already_passes"),
        (False, 0, 1, "base_environment_or_collection_error"),
        (False, 0, 0, "base_no_functional_failure"),
    ],
)
def test_health_requires_real_base_failure(
    base_resolved: bool, failures: int, errors: int, reason: str
) -> None:
    base = {
        "resolved": base_resolved,
        "junit": {"valid": True, "failures": failures, "errors": errors},
    }
    gold = {"resolved": True, "junit": {"valid": True, "passed": 1}}
    healthy, actual_reason = health_outcome(base, gold)
    assert actual_reason == reason
    assert healthy == (reason == "functional_fail_to_pass")
