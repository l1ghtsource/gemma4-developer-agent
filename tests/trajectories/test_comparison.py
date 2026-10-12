import gzip
import json
from pathlib import Path

import pytest

from gemma4_agent.trajectories.comparison import (
    compare_compression_experiment,
    fresh_compression_usage,
)
from gemma4_agent.trajectories.contracts import digest, write_json


def prepare_arm(root: Path, ids: list[str], accepted: set[str], retry: bool = False) -> None:
    for iid in ids:
        successful = iid in accepted
        attempts = [
            {
                "verified": successful,
                "error": None if successful else "Semantic review rejected replay",
                "budget": {"passed": True, "sequence_tokens": 8000, "virtual_l4_s": 90},
            }
        ]
        if retry and successful:
            attempts.insert(
                0, {"verified": False, "error": "Semantic proof invents an observation"}
            )
        write_json(
            root / "artifacts" / iid / "result.json",
            {"accepted": successful, "attempts": [{"verified": True, "compressions": attempts}]},
        )
    write_json(
        root / "sft-audit.json",
        {
            "completed": len(ids),
            "accepted": len(accepted),
            "additional_audit_rejections": [],
            "complete": False,
        },
    )
    (root / "sft-audited.jsonl").write_text(
        "".join(json.dumps({"instance_id": iid}) + "\n" for iid in ids if iid in accepted)
    )


@pytest.fixture
def experiment(tmp_path: Path) -> Path:
    experiment = tmp_path / "experiment"
    ids = ["repo-a-1", "repo-b-2"]
    write_json(experiment / "splits/task_ids.json", ids)
    a = tmp_path / "A"
    e = tmp_path / "E"
    prepare_arm(a, ids, {ids[0]})
    prepare_arm(e, ids, {ids[1]}, retry=True)
    write_json(
        experiment / "run.json",
        {
            "task_ids_sha256": digest(experiment / "splits/task_ids.json"),
            "arms": {"A": {"root": str(a)}, "E": {"root": str(e)}},
        },
    )
    return experiment


def test_comparison_preserves_fixed_denominators_retries_and_matched_losses(
    experiment: Path,
) -> None:
    report = compare_compression_experiment(experiment, experiment / "analysis.json")
    assert report["planned_outcomes"] == report["completed_outcomes"] == 4
    a, e = report["arms"]["A"], report["arms"]["E"]
    assert a["first_compression_attempt_accepted"] == 1
    assert e["first_compression_attempt_accepted"] == 0
    assert e["any_compression_attempt_accepted"] == 1
    assert e["gains_vs_control"] == ["repo-b-2"]
    assert e["losses_vs_control"] == ["repo-a-1"]
    assert e["rejected_ids_and_reasons"]["repo-a-1"] == ["semantic_review"]
    assert e["accepted_sequence_tokens_median"] == 8000
    assert not e["manifest_full_cohort_complete"]


def test_comparison_refuses_unfinished_or_unregistered_exports(experiment: Path) -> None:
    run = json.loads((experiment / "run.json").read_text())
    root = Path(run["arms"]["E"]["root"])
    result = root / "artifacts/repo-a-1/result.json"
    result.unlink()
    with pytest.raises(ValueError, match="unfinished"):
        compare_compression_experiment(experiment, experiment / "analysis.json")
    prepare_arm(root, ["repo-a-1", "repo-b-2"], {"repo-b-2"})
    (root / "sft-audited.jsonl").write_text(json.dumps({"instance_id": "outside-3"}) + "\n")
    with pytest.raises(ValueError, match="unregistered"):
        compare_compression_experiment(experiment, experiment / "analysis.json")


def test_fresh_cost_excludes_inherited_originals_and_keeps_unknown_usage(tmp_path: Path) -> None:
    original = tmp_path / "artifacts/repo-1/teacher-0"
    original.mkdir(parents=True)
    with gzip.open(original / "requests.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"inherited": True}) + "\n")
    stage = original / "compressed-0/semantic-review"
    stage.mkdir(parents=True)
    with gzip.open(stage / "requests.jsonl.gz", "wt") as stream:
        stream.write("{}\n{}\n")
    with gzip.open(stage / "provider.jsonl.gz", "wt") as stream:
        stream.write("{}\n")
    write_json(stage / "usage.json", {"calls": [{"usage": {"prompt_tokens": 7}, "wall_s": 1.5}]})
    cost = fresh_compression_usage(tmp_path)
    assert cost["requests"] == 2
    assert cost["responses"] == 1
    assert cost["usage_entries"] == 1
    assert cost["calls_with_complete_usage"] == 0
    assert cost["prompt_tokens"] == 7
    assert not cost["complete_fresh_cost"]
    assert cost["unknown"][0]["stage"] == "artifacts/repo-1/teacher-0/compressed-0/semantic-review"
