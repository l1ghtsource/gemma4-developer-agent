import asyncio
import json

import pytest

from gemma4_agent.task_curation import runner
from gemma4_agent.task_curation.contracts import sha_file
from gemma4_agent.task_curation.selection_scope import validate_selection_scope
from tests.task_curation.test_repository import archive as archive
from tests.task_curation.test_repository_flow import GOOD, action
from tests.task_curation.test_repository_flow import native as native
from tests.task_curation.test_repository_flow import repository_entry as repository_entry


@pytest.mark.parametrize("decision", ["accept", "problem", "missing"])
def test_full_selection_keeps_originals_without_repair_policy(
    repository_entry, tmp_path, config, native, decision
):
    scripts, bodies, _, _ = native
    answer = dict(GOOD)
    if decision == "problem":
        answer = {"problems": ["Assertion contradicts issue"], "missing_context": []}
    if decision == "missing":
        answer = {"problems": [], "missing_context": ["External specification absent"]}
        scripts["test_review-0"] = [
            [action("search_text", query="missing specification")],
            [action("submit_review", **answer)],
        ]
    else:
        scripts["test_review-0"] = [[action("submit_review", **answer)]]
    entries = [{**repository_entry, "task_id": f"original-{i}"} for i in range(51)]
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text("".join(json.dumps(e) + "\n" for e in entries))
    cfg = tmp_path / "config.json"
    cfg.write_text(config.model_dump_json())
    policy = tmp_path / "review.md"
    policy.write_text("Review only original issue and tests")
    reg = {
        "scope": "task_issue_test_curation_v1",
        "protocol": "repository_review_v3",
        "selection_mode": "originals_only_full_corpus",
        "human_authorized_full_corpus": True,
        "reference_review_enabled": False,
        "output": str(tmp_path / "output"),
        "candidates": str(candidates),
        "config": str(cfg),
        "task_ids": [e["task_id"] for e in entries],
        "workers": 2,
        "repair_rounds": 0,
        "repository_limits": None,
        "max_model_requests": None,
        "test_review_policy": str(policy),
        "input_hashes": {str(p): sha_file(p) for p in (candidates, cfg, policy)},
    }
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(reg))
    result = asyncio.run(runner.run(path))
    status = {
        "accept": "accepted_original",
        "problem": "semantic_rejected",
        "missing": "needs_external_context",
    }[decision]
    assert result["counts"] == {status: 51}
    assert result["cost"]["requests"] == (102 if decision == "missing" else 51)
    assert result["all_inputs_unchanged"]
    assert all(stage == "test_review-0" for stage, _ in bodies)
    for i, entry in enumerate(entries):
        task = tmp_path / f"output/tasks/{i:05d}"
        assert json.loads((task / "candidate-0.json").read_text()) == entry["task"]
        assert not list(task.glob("repair*"))
        row = json.loads((task / "result.json").read_text())
        assert row["repaired"] is False
        assert row["reference_review_performed"] is False
        if decision == "accept":
            assert row["final_task"] == entry["task"]
        else:
            assert "final_task" not in row


@pytest.mark.parametrize(
    "change",
    [
        {"human_authorized_full_corpus": False},
        {"human_authorized_full_corpus": "true"},
        {"repair_rounds": 1},
        {"reference_review_enabled": True},
        {"selection_mode": "unknown"},
        {"protocol": "repository_review_v2"},
    ],
)
def test_full_selection_cannot_enable_repairs_or_implicit_scope(change):
    reg = {
        "selection_mode": "originals_only_full_corpus",
        "human_authorized_full_corpus": True,
        "repair_rounds": 0,
        "reference_review_enabled": False,
        "protocol": "repository_review_v3",
    }
    reg.update(change)
    with pytest.raises(ValueError, match="explicit human-authorized"):
        validate_selection_scope(reg, str(reg["protocol"]), 4812)


def test_historical_pilot_bound_preserved():
    validate_selection_scope({}, "repository_review_v3", 50)
    with pytest.raises(ValueError, match="at most 50"):
        validate_selection_scope({}, "repository_review_v3", 51)
