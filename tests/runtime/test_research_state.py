import json
from pathlib import Path

import pytest

from scripts import ROOT
from scripts.runtime.research_state import (
    classify_result,
    next_attempt,
    observations,
    seed_candidate,
    stripped_sample,
    tree_digest,
    tree_hashes,
    verify_snapshot,
    write_json,
)
from scripts.runtime.runtime_tools import sha256


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    source = tmp_path / "sample"
    for path, text in {
        "agent.yaml": "name: root\nadapter: main_lora\ninstruction: !include prompts/system.md\n",
        "sub_agents/analyzer.yaml": "name: analyzer\nadapter: tool_lora\n",
        "prompts/system.md": "Preserve this prompt exactly.\n",
        "configs/sampling.yaml": "temperature: 0.2\ntop_p: 0.95\n",
        "adapters/main_lora/adapter_config.json": "{}\n",
    }.items():
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return source


def test_baseline_changes_only_adapter_declarations_and_weights(
    sample: Path, tmp_path: Path
) -> None:
    before = tree_digest(sample)
    stripped_sample(sample, tmp_path / "candidate")
    assert tree_digest(sample) == before
    candidate = tmp_path / "candidate"
    assert not (candidate / "adapters").exists()
    for relative in tree_hashes(candidate):
        expected = (sample / relative).read_text()
        expected = expected.replace("adapter: main_lora\n", "").replace("adapter: tool_lora\n", "")
        assert (candidate / relative).read_text() == expected
    with pytest.raises(FileExistsError):
        stripped_sample(sample, candidate)


@pytest.mark.parametrize("seed", [0, 1])
def test_seed_is_the_only_sampling_change(sample: Path, tmp_path: Path, seed: int) -> None:
    target = tmp_path / f"seed-{seed}"
    seed_candidate(sample, target, seed)
    assert (target / "configs/sampling.yaml").read_text() == (
        (sample / "configs/sampling.yaml").read_text() + f"seed: {seed}\n"
    )
    assert (target / "prompts/system.md").read_bytes() == (
        sample / "prompts/system.md"
    ).read_bytes()


def test_resume_retains_unfinished_attempt_and_refuses_completed_observation(
    tmp_path: Path,
) -> None:
    first = next_attempt(tmp_path / "observation")
    (first / "trace.json").write_text("retained evidence")
    second = next_attempt(tmp_path / "observation")
    assert first != second
    assert (first / "trace.json").read_text() == "retained evidence"
    write_json(first.parent / "observation.json", {"resolved": False}, exclusive=True)
    with pytest.raises(FileExistsError):
        next_attempt(first.parent)
    with pytest.raises(FileExistsError):
        write_json(first.parent / "observation.json", {"resolved": True}, exclusive=True)


def test_frozen_snapshot_rejects_changes_and_added_solver_files(tmp_path: Path) -> None:
    candidate = tmp_path / "config/submission"
    candidate.mkdir(parents=True)
    prompt = candidate / "prompt.md"
    prompt.write_text("original")
    write_json(
        tmp_path / "run.json",
        {
            "input_hashes": {"config/submission/prompt.md": sha256(prompt)},
            "candidate_trees": {"config/submission": tree_digest(candidate)},
        },
    )
    verify_snapshot(tmp_path)
    (candidate / "extra.md").write_text("unregistered prompt")
    with pytest.raises(ValueError, match="file set"):
        verify_snapshot(tmp_path)
    prompt.write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        verify_snapshot(tmp_path)


def test_observations_follow_seed_then_frozen_task_order_and_reject_unplanned(
    tmp_path: Path,
) -> None:
    for iid, seed in (("b", 0), ("a", 0), ("b", 1)):
        write_json(
            tmp_path / f"artifacts/seed-{seed}/{iid}/observation.json",
            {"instance_id": iid, "seed": seed},
            exclusive=True,
        )
    assert [(r["instance_id"], r["seed"]) for r in observations(tmp_path, ["b", "a"], [0, 1])] == [
        ("b", 0),
        ("a", 0),
        ("b", 1),
    ]
    with pytest.raises(ValueError, match="unplanned"):
        observations(tmp_path, ["a"], [0])


def test_unseeded_replicates_resume_in_frozen_task_order(tmp_path: Path) -> None:
    for iid in ("a", "b"):
        write_json(
            tmp_path / f"artifacts/replicate-0/{iid}/observation.json",
            {"instance_id": iid, "seed": None, "replicate_id": 0},
            exclusive=True,
        )
    rows = observations(tmp_path, ["b", "a"], [0], key_name="replicate_id")
    assert [row["instance_id"] for row in rows] == ["b", "a"]
    assert all(row["seed"] is None for row in rows)
    with pytest.raises(ValueError, match="unplanned"):
        observations(tmp_path, ["a"], [0], key_name="replicate_id")


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"resolved": True, "error_message": "timed out", "agent_patch": ""}, ("pass", None)),
        (
            {"resolved": False, "agent_patch": "", "error_message": "timed out"},
            ("timeout", "timeout"),
        ),
        (
            {"resolved": False, "agent_patch": "patch", "test_exit_code": 1},
            ("fail", "verification"),
        ),
        ({"resolved": False, "agent_patch": "", "test_exit_code": 1}, ("no_patch", "submission")),
        (
            {"resolved": False, "error_message": "Failed to apply agent patch"},
            ("invalid_patch", "submission"),
        ),
    ],
)
def test_failure_accounting_never_rewrites_official_pass(result: dict, expected: tuple) -> None:
    assert classify_result(result) == expected


def test_no_holdout_ids_or_labels_in_solver_artifacts(sample: Path, tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    stripped_sample(sample, candidate)
    assert set(tree_hashes(candidate)) == {
        "agent.yaml",
        "sub_agents/analyzer.yaml",
        "prompts/system.md",
        "configs/sampling.yaml",
    }
    manifest = json.loads((ROOT / "experiments/_splits/cv_v1/manifest.json").read_text())
    assert manifest["counts"]["dev"]["n"] == 75
