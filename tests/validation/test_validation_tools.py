import json
from pathlib import Path

import pytest

from scripts.validation import build_splits as splits
from scripts.validation import summarize_eval as metrics
from scripts.validation.build_splits import SplitMetadata
from scripts.validation.summarize_eval import EvaluationRow, HealthManifest


@pytest.fixture
def metadata_rows() -> list[SplitMetadata]:
    return [
        {
            "instance_id": f"task_{i}",
            "repo": "org/repo",
            "base_commit": str(i // 2),
            "created_at": f"2026-01-{i + 1:02d}T00:00:00Z",
        }
        for i in range(10)
    ]


@pytest.fixture
def observations() -> list[EvaluationRow]:
    return [
        {
            "instance_id": iid,
            "repo": "org/repo",
            "seed": seed,
            "resolved": iid == "a",
            "outcome": "pass" if iid == "a" else "env_error",
            "env_healthy": iid == "a",
            "agent_wall_s": 10,
            "setup_wall_s": 2,
            "n_tool_calls": 3,
        }
        for iid in ["a", "b"]
        for seed in [0, 1]
    ]


def test_temporal_groups_never_cross_and_singleton_is_diagnostic(
    metadata_rows: list[SplitMetadata],
) -> None:
    rows: list[SplitMetadata] = [
        *metadata_rows,
        {
            "instance_id": "one",
            "repo": "org/one",
            "base_commit": "x",
            "created_at": "2026-01-01T00:00:00Z",
        },
    ]
    plan, _, diagnostic = splits.make_plan(rows)
    role = {iid: name for name, ids in plan.items() if name != "smoke" for iid in ids}
    assert set(role) == {r["instance_id"] for r in rows}
    for i in range(0, 10, 2):
        assert role[f"task_{i}"] == role[f"task_{i + 1}"]
    assert plan["final_holdout"] == ["task_8", "task_9"]
    assert plan["selection"] == ["task_6", "task_7"]
    assert role["one"] == "dev"
    assert diagnostic == ["org/one"]
    assert set(plan["smoke"]) <= set(plan["dev"])


def test_freeze_checks_tampering_and_never_overwrites(
    tmp_path: Path,
    metadata_rows: list[SplitMetadata],
) -> None:
    source = tmp_path / "tasks.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in metadata_rows))
    out = tmp_path / "split"
    splits.freeze(source, out)
    splits.freeze(source, out, check=True)
    (out / "dev_ids.txt").write_text("tampered\n")
    with pytest.raises(ValueError, match="Frozen split modified"):
        splits.freeze(source, out)
    assert (out / "dev_ids.txt").read_text() == "tampered\n"


def test_all_denominator_and_seed_repeats_are_explicit(
    observations: list[EvaluationRow],
) -> None:
    result = metrics.summarize(observations, ["a", "b"], [0, 1])
    assert result["resolve_rate_all"] == 0.5
    assert result["resolve_rate_healthy"] == 1
    assert result["n_tasks"] == 2
    assert result["n_eval"] == 4
    assert result["by_seed"]["0"]["sum_setup_plus_agent_wall_s"] == 24
    assert result["pass_at_k"] is None


@pytest.fixture
def unseeded_observations(observations: list[EvaluationRow]) -> list[EvaluationRow]:
    return [{**row, "seed": None, "replicate_id": 0} for row in observations[::2]]


def test_unseeded_sample_preserves_denominator_without_claiming_seed_zero(
    unseeded_observations: list[EvaluationRow],
) -> None:
    result = metrics.summarize(unseeded_observations, ["a", "b"], [], replicates=[0])
    assert result["n_eval"] == result["n_tasks"] == 2
    assert result["resolve_rate_all"] == 0.5
    assert result["resolve_rate_healthy"] == 1
    assert result["n_env_error"] == 1
    assert result["seeds"] == []
    assert result["by_seed"] == {}
    assert result["by_replicate"]["0"]["sum_setup_plus_agent_wall_s"] == 24
    assert result["pass_at_k"] is None


@pytest.mark.parametrize(
    ("failure", "message"),
    [("partial", "Incomplete"), ("duplicate", "Duplicate"), ("seeded", "fixed seed")],
)
def test_unseeded_sample_rejects_incomplete_duplicate_or_injected_seed(
    unseeded_observations: list[EvaluationRow], failure: str, message: str
) -> None:
    if failure == "partial":
        unseeded_observations.pop()
    elif failure == "duplicate":
        unseeded_observations.append(unseeded_observations[0])
    else:
        unseeded_observations[0]["seed"] = 0
    with pytest.raises(ValueError, match=message):
        metrics.summarize(unseeded_observations, ["a", "b"], [], replicates=[0])


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("partial", "Incomplete run"),
        ("duplicate", "Duplicate or unplanned"),
        ("false_solve", "resolved/outcome conflict"),
    ],
)
def test_partial_duplicate_and_false_solve_are_rejected(
    observations: list[EvaluationRow],
    failure: str,
    message: str,
) -> None:
    rows = observations.copy()
    if failure == "partial":
        rows.pop()
    elif failure == "duplicate":
        rows.append(rows[0])
    else:
        rows[0] = {**rows[0], "resolved": False}
    with pytest.raises(ValueError, match=message):
        metrics.summarize(rows, ["a", "b"], [0, 1])


def test_frozen_health_mask_cannot_be_changed_after_failure(
    observations: list[EvaluationRow],
) -> None:
    health: HealthManifest = {
        "tasks": {
            "a": {"repo": "org/repo", "env_healthy": True},
            "b": {"repo": "org/repo", "env_healthy": True},
        }
    }
    with pytest.raises(ValueError, match="frozen health manifest"):
        metrics.summarize(observations, ["a", "b"], [0, 1], health_manifest=health)
    rows: list[EvaluationRow] = [{**row, "env_healthy": True} for row in observations]
    result = metrics.summarize(rows, ["a", "b"], [0, 1], health_manifest=health)
    assert result["resolve_rate_healthy"] == 0.5
    assert result["n_env_error"] == 2
    assert result["n_health_mask_excluded"] == 0


def test_singleton_macro_is_explicit_and_does_not_change_micro(
    observations: list[EvaluationRow],
) -> None:
    rows: list[EvaluationRow] = [
        {**row, "repo": "encode/httpx" if row["instance_id"] == "a" else "org/repo"}
        for row in observations
    ]
    result = metrics.summarize(rows, ["a", "b"], [0, 1], ["encode/httpx"])
    assert result["resolve_rate_all"] == 0.5
    assert result["resolve_rate_macro_repos"] == 0


def test_health_exclusion_never_rewrites_actual_scorer_pass(
    observations: list[EvaluationRow],
) -> None:
    rows: list[EvaluationRow] = [
        {**row, "resolved": True, "outcome": "pass"} for row in observations
    ]
    health: HealthManifest = {
        "tasks": {
            "a": {"repo": "org/repo", "env_healthy": True},
            "b": {"repo": "org/repo", "env_healthy": False},
        }
    }
    result = metrics.summarize(rows, ["a", "b"], [0, 1], health_manifest=health)
    assert result["resolve_rate_all"] == 1.0
    assert result["resolve_rate_healthy"] == 1.0
    assert result["n_env_error"] == 0
    assert result["n_health_mask_excluded"] == 2
