import asyncio
import json

import pytest

from gemma4_agent.task_curation import runner
from tests.task_curation.test_repository import archive as archive
from tests.task_curation.test_repository_flow import GOOD, TEST, action
from tests.task_curation.test_repository_flow import native as native
from tests.task_curation.test_repository_flow import repository_entry as repository_entry

POLICIES = {"test_review": "Review issue and tests", "repair": "Repair concrete defects"}


def single(entry, root, config, rounds=1):
    return asyncio.run(
        runner.curate_one(entry, root, config, POLICIES, rounds, "repository_review_v3")
    )


def test_single_original_never_calls_reference(repository_entry, tmp_path, config, native):
    scripts, bodies, _, _ = native
    scripts["test_review-0"] = [[action("submit_review", **GOOD)]]
    result = single(repository_entry, tmp_path / "out", config)
    assert result["status"] == "accepted_original"
    assert result["final_task"] == repository_entry["task"]
    assert result["cost"]["requests"] == result["cost"]["known_costed"] == 1
    assert result["reference_review_performed"] is False
    assert result["reference_consistency_verified"] is False
    assert not result["native_revalidated"]
    assert not result["training_qualified"]
    assert list(result["versions"][0]["reviews"]) == ["test_review"]
    assert [stage for stage, _ in bodies] == ["test_review-0"]
    assert "PRIVATE_REFERENCE" not in json.dumps(bodies)
    assert not list((tmp_path / "out").glob("reference*"))


@pytest.mark.parametrize("lost_requirement", [False, True])
def test_one_repair_is_fresh_with_original_issue_and_no_reference(
    repository_entry, tmp_path, config, native, lost_requirement
):
    scripts, bodies, _, _ = native
    scripts["test_review-0"] = [
        [action("submit_review", problems=["OLD_FINDING"], missing_context=[])]
    ]
    original = repository_entry["task"]["problem_statement"]
    scripts["repair-1"] = [
        [
            action(
                "submit_repair",
                explanation="OLD_RATIONALE",
                possible=True,
                issue_replacement="Changed request" if lost_requirement else None,
                test_edits=[
                    {
                        "reason": "Assert returned value",
                        "path": TEST,
                        "start_line": 4,
                        "end_line": 4,
                        "new_lines": ['    assert label() == "ok"'],
                    }
                ],
            )
        ]
    ]
    fresh = {
        "problems": ["Original behavior removed"] if lost_requirement else [],
        "missing_context": [],
    }
    scripts["test_review-1"] = [[action("submit_review", **fresh)]]
    result = single(repository_entry, tmp_path / "out", config)
    assert result["status"] == ("semantic_rejected" if lost_requirement else "accepted_repaired")
    assert result["cost"]["requests"] == 3
    assert [stage for stage, _ in bodies] == ["test_review-0", "repair-1", "test_review-1"]
    wire = bodies[-1][1]
    initial = json.loads(wire["messages"][1]["content"])
    assert initial["original_issue"] == original
    assert initial["current_issue"] == ("Changed request" if lost_requirement else original)
    assert all(
        word not in json.dumps(wire)
        for word in ["OLD_FINDING", "OLD_RATIONALE", "PRIVATE_REFERENCE"]
    )
    assert json.loads((tmp_path / "out/candidate-0.json").read_text()) == repository_entry["task"]
    assert (tmp_path / "out/repair-static-1.json").exists()
    if not lost_requirement:
        assert result["final_task"]["patch"] == repository_entry["task"]["patch"]
        assert "FAIL_TO_PASS" not in result["final_task"]


@pytest.mark.parametrize("failure", ["context", "length", "timeout"])
def test_single_failure_never_accepts_or_invokes_reference(
    repository_entry, tmp_path, config, native, failure
):
    scripts, bodies, failures, counts = native
    scripts["test_review-0"] = [[action("submit_review", **GOOD)]]
    if failure == "context":
        counts["test_review-0"] = 120000
    else:
        failures["test_review-0"] = failure
    result = single(repository_entry, tmp_path / "out", config)
    assert result["status"] == (
        "review_budget_exhausted" if failure == "context" else "technical_failure"
    )
    assert not result["judge_passed"]
    assert "final_task" not in result
    assert result["cost"]["requests"] == (0 if failure == "context" else 1)
    assert result["cost"]["unknown"] == (1 if failure == "timeout" else 0)
    assert all(stage == "test_review-0" for stage, _ in bodies)
