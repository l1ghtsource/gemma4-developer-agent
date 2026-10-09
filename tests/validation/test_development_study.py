import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.development_study import study_candidate, validate_probe
from scripts.runtime.research_state import tree_digest


@pytest.fixture
def registered(tmp_path: Path) -> tuple[Path, dict]:
    run = tmp_path / "experiments/2026-10-09_001_fixture"
    submission = run / "config/submission"
    submission.mkdir(parents=True)
    (submission / "agent.yaml").write_text("frozen package\n")
    digest = tree_digest(submission)
    (run / "run.json").write_text(json.dumps({"candidate_sha256": digest}))
    (run / "metrics.json").write_text(json.dumps({"status": "done"}))
    (run / "config/candidate_source.json").write_text(
        json.dumps({"method": "baseline", "variant": "guarded", "single_change": "original"})
    )
    return tmp_path, {
        "method": "baseline",
        "variant": "guarded",
        "candidate_run": run.name,
        "candidate_sha256": digest,
    }


def test_followup_copies_exact_package_and_keeps_original_inputs(registered: tuple) -> None:
    root, item = registered
    original = root / "experiments" / item["candidate_run"]
    before = (original / "config/candidate_source.json").read_bytes()
    result = study_candidate(root, item, root / "followup")
    assert tree_digest(result) == item["candidate_sha256"]
    assert (original / "config/candidate_source.json").read_bytes() == before
    metadata = json.loads((result.parent / "candidate_source.json").read_text())
    assert metadata["parent_exp"] == original.name


@pytest.mark.parametrize("changed", ["package", "digest", "status", "identity"])
def test_followup_rejects_mutation_or_incomplete_parent(registered: tuple, changed: str) -> None:
    root, item = registered
    original = root / "experiments" / item["candidate_run"]
    if changed == "package":
        (original / "config/submission/agent.yaml").write_text("changed\n")
    elif changed == "digest":
        item["candidate_sha256"] = "wrong"
    elif changed == "status":
        (original / "metrics.json").write_text(json.dumps({"status": "running"}))
    else:
        item["variant"] = "different"
    with pytest.raises(
        ValueError, match=r"digest mismatch|complete candidate|method/variant mismatch"
    ):
        study_candidate(root, item, root / "followup")


def test_prepared_package_uses_its_frozen_bytes_not_the_current_builder(registered: tuple) -> None:
    root, item = registered
    registered_run = root / "experiments" / item.pop("candidate_run")
    prepared = root / ".runtime/diagnostics/prepared"
    import shutil

    shutil.copytree(registered_run / "config", prepared)
    metadata = json.loads((prepared / "candidate_source.json").read_text())
    metadata["candidate_sha256"] = item["candidate_sha256"]
    (prepared / "candidate_source.json").write_text(json.dumps(metadata))
    item["candidate_directory"] = str(prepared.relative_to(root))
    result = study_candidate(root, item, root / "result")
    assert tree_digest(result) == item["candidate_sha256"]
    (prepared / "submission/agent.yaml").write_text("unexpected mutation")
    with pytest.raises(ValueError, match="digest mismatch"):
        study_candidate(root, item, root / "mutated")


@pytest.mark.parametrize("submissions", [0, 1, 2])
def test_finisher_probe_requires_the_stage_not_only_a_recovered_passing_diff(
    tmp_path: Path, submissions: int
) -> None:
    metadata = tmp_path / "config/candidate_source.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"stage_sampling": {"finish": {}}}))
    case = tmp_path / "artifacts/fixture"
    (case / "evaluator/traces").mkdir(parents=True)
    (case / "observation.json").write_text(
        json.dumps({"resolved": True, "l4_clock_complete": True, "http_sampling_errors": []})
    )
    steps = [
        {
            "tool_calls": [
                {
                    "tool_call_id": str(n),
                    "function_name": "submit_patch",
                    "arguments": {},
                    "extra": {"author": "patch_finisher"},
                }
            ]
        }
        for n in range(submissions)
    ]
    (case / "evaluator/traces/trace_fixture.json").write_text(json.dumps({"steps": steps}))
    if submissions == 1:
        validate_probe(tmp_path, "fixture")
    else:
        with pytest.raises(ValueError, match="exactly once"):
            validate_probe(tmp_path, "fixture")
