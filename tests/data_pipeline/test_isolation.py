from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.collection import freeze
from gemma4_agent.data_pipeline.dedup import excluded_duplicates
from gemma4_agent.data_pipeline.export import solver_record
from gemma4_agent.data_pipeline.models import Candidate, PipelineConfig, Repository
from gemma4_agent.data_pipeline.snapshot import build_snapshot, git


def test_solver_payload_does_not_contain_evaluator_labels(candidate: Candidate) -> None:
    assert set(solver_record(candidate)) == {
        "instance_id",
        "repo",
        "base_commit",
        "problem_statement",
        "created_at",
        "hints_text",
    }


def test_cross_pool_duplicate_component_excluded_in_full(candidate: Candidate) -> None:
    other = candidate.model_copy(
        update={"task_id": "other__repo-2", "pool": "external_blind", "family": "other"}
    )
    assert excluded_duplicates([candidate, other], 0.85) == {
        candidate.task_id: "cross_pool_duplicate_component",
        other.task_id: "cross_pool_duplicate_component",
    }


def test_fuzzy_duplicate_with_different_patch_hash(candidate: Candidate) -> None:
    other = candidate.model_copy(
        update={
            "task_id": "owner__repo-3",
            "patch_sha256": "different",
            "test_patch_sha256": "different",
            "base_commit": "different",
            "issue_numbers": [3],
        }
    )
    assert excluded_duplicates([candidate, other], 0.85) == {other.task_id: "duplicate_component"}


def test_owner_cannot_straddle_pools() -> None:
    with pytest.raises(ValueError, match="overlaps pools"):
        PipelineConfig(
            blocked_owners=[],
            repositories=[
                Repository(repo="owner/a", family="a", pool="external_dev", domain="cli"),
                Repository(repo="owner/b", family="b", pool="external_blind", domain="cli"),
            ],
        )


def test_config_freeze_cannot_be_silently_changed(tmp_path: Path) -> None:
    config = PipelineConfig(blocked_owners=[], repositories=[])
    freeze(config, tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        freeze(config.model_copy(update={"max_files": 15}), tmp_path)


def test_snapshot_contains_exact_base_and_no_future_history(tmp_path: Path) -> None:
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init", "--quiet")
    git(repo, "config", "user.email", "test@example.test")
    git(repo, "config", "user.name", "Test")
    (repo / "LICENSE").write_text("Permission is hereby granted")
    (repo / "package.py").write_text("value = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "base")
    base = git(repo, "rev-parse", "HEAD").strip()
    (repo / "package.py").write_text("value = 2\n")
    git(repo, "commit", "--quiet", "-am", "future fix")
    output = tmp_path / "snapshot"
    output.mkdir()
    build_snapshot(repo, base, output / "snapshot.tgz")
    assert (output / "checkout/package.py").read_text() == "value = 1\n"
    assert git(output / "checkout", "rev-list", "--count", "HEAD").strip() == "1"
