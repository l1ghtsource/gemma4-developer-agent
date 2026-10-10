import json
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline import corpus_export
from gemma4_agent.data_pipeline.collection import freeze
from gemma4_agent.data_pipeline.mass_verification import VerificationQueue
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Repository,
    StageResult,
    Verification,
    sha256,
    write_json,
)
from gemma4_agent.data_pipeline.review import record_review


@pytest.mark.parametrize("state", ["pending", "environment_blocked", "internal_error"])
def test_final_export_refuses_unresolved_candidates(
    tmp_path: Path, candidate: Candidate, state: str
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    if state != "pending":
        queue.finish(candidate.task_id, state, None, "environment problem")
    destination = tmp_path / "release"
    with pytest.raises(ValueError, match="all candidates resolved"):
        corpus_export.export_corpus(tmp_path, destination, review_roots=[])
    assert not destination.exists()


@pytest.mark.parametrize("decision", [None, "accepted", "quarantine"])
def test_release_needs_no_manual_review_and_preserves_known_exclusions(
    tmp_path: Path,
    candidate: Candidate,
    monkeypatch: pytest.MonkeyPatch,
    stages: list[StageResult],
    decision: str | None,
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    root = run / "attempts" / candidate.task_id / "1"
    source = root / "candidates" / candidate.task_id
    source.mkdir(parents=True)
    profile = Repository(
        repo=candidate.repo, family=candidate.family, pool="external_dev", domain="cli"
    )
    config = PipelineConfig(repositories=[profile], blocked_owners=[])
    config_hash = freeze(config, root)
    write_json(source / "candidate.json", candidate.model_dump(mode="json"))
    write_json(source / "issue_sources.json", [])
    (source / "snapshot.tgz").write_bytes(b"base repository")
    (source / "patch.diff").write_text("private production patch")
    (source / "test_patch.diff").write_text("private withheld test")
    for stage in stages:
        stage.tests = {f"tests/test_x.py::test_{key}": value for key, value in stage.tests.items()}
    record = Verification(
        task_id=candidate.task_id,
        status="accepted",
        reasons=[],
        image_id="sha256:image",
        base_image_digest="base",
        platform="linux/amd64",
        install_lock_sha256="lock",
        config_sha256=config_hash,
        candidate_sha256=sha256(candidate.model_dump_json()),
        implementation_sha256="code",
        stages=stages,
        required_f2p=["tests/test_x.py::test_new"],
        required_p2p=["tests/test_x.py::test_old"],
    )
    verification = source / "verification.json"
    write_json(verification, record.model_dump(mode="json"))
    queue = VerificationQueue(run / "queue.sqlite3")
    queue.add(candidate)
    queue.finish(candidate.task_id, "native_accepted", verification, "passed")
    monkeypatch.setattr(corpus_export, "check_assets", lambda *_: None)
    monkeypatch.setattr(corpus_export, "historical_problem", lambda *_: candidate.problem_statement)
    destination = tmp_path / "release"
    if decision is not None:
        record_review(
            root,
            candidate.task_id,
            "accepted" if decision == "accepted" else "quarantine",
            "Original issue matches the tested behavior and does not disclose the patch.",
        )
    manifest = corpus_export.export_corpus(run, destination, review_roots=[])
    assert manifest["is_final"]
    assert not manifest["manual_review_required"]
    if decision == "quarantine":
        assert manifest["accepted_count"] == 0
        assert manifest["known_quality_excluded"] == [candidate.task_id]
        assert (destination / "solver/tasks.jsonl").read_text() == ""
        return
    assert manifest["accepted_count"] == manifest["total_candidates"] == 1
    solver = (destination / "solver/tasks.jsonl").read_text()
    assert "private" not in solver
    assert "FAIL_TO_PASS" not in solver
    evaluator = json.loads((destination / "evaluator/tasks.jsonl").read_text())
    assert evaluator["patch"] == "private production patch"
    assert evaluator["test_patch"] == "private withheld test"
    assert evaluator["FAIL_TO_PASS"] == ["test_new"]
    assert manifest["files"]["solver/tasks.jsonl"] == sha256(solver)
    with pytest.raises(ValueError, match="immutable"):
        corpus_export.export_corpus(run, destination, review_roots=[])
