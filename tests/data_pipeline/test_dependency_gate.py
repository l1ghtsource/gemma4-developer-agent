import json
from pathlib import Path

import pytest

from gemma4_agent.data_pipeline.dependency_gate import (
    environment_implementation_hash,
    environment_inputs_hash,
    held_runtime_tasks,
)
from gemma4_agent.data_pipeline.mass_verification import (
    VerificationQueue,
    retry_changed_environments,
)
from gemma4_agent.data_pipeline.models import Candidate, write_json


def test_held_task_stays_pending_while_other_jobs_run(tmp_path: Path, candidate: Candidate) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    other = candidate.model_copy(update={"task_id": "owner__other-2"})
    queue.add(other)
    job = queue.claim({candidate.task_id})
    assert job is not None
    assert job["task_id"] == other.task_id
    assert queue.claim({candidate.task_id}) is None
    rows = {row["task_id"]: row for row in queue.rows()}
    assert rows[candidate.task_id]["state"] == "pending"
    assert rows[candidate.task_id]["attempts"] == 0


def test_environment_failure_retries_only_after_inputs_change(
    tmp_path: Path, candidate: Candidate
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    job = queue.claim()
    assert job
    receipt = (
        tmp_path / "attempts" / candidate.task_id / str(job["attempts"]) / "environment-inputs.json"
    )
    write_json(receipt, {"sha256": environment_inputs_hash(tmp_path, candidate.task_id, "code")})
    queue.finish(candidate.task_id, "environment_blocked", None, "missing dependency")
    assert retry_changed_environments(queue, tmp_path, "code") == 0
    write_json(tmp_path / "extra-dependencies" / (candidate.task_id + ".json"), ["needed-package"])
    assert retry_changed_environments(queue, tmp_path, "code") == 1
    assert queue.rows()[0]["attempts"] == 1
    assert queue.rows()[0]["state"] == "pending"
    assert retry_changed_environments(queue, tmp_path, "code") == 0


def test_reporting_and_cleanup_changes_do_not_change_environment_fingerprint(
    tmp_path: Path,
) -> None:
    module = tmp_path / "mass_verification.py"
    module.write_text("MODULE_PACKAGES={'pkg':'package'}\ndef missing_packages(): return ['pkg']\n")
    original = environment_implementation_hash(tmp_path)
    module.write_text(module.read_text() + "\ndef cleanup(): return 'new behavior'\n")
    assert environment_implementation_hash(tmp_path) == original
    (tmp_path / "environment.py").write_text("REQUIREMENTS=['corrected-package']\n")
    assert environment_implementation_hash(tmp_path) != original


@pytest.mark.parametrize("version_matches", [False, True])
def test_reviewed_retry_scope_keeps_unaffected_failures_with_evidence(
    tmp_path: Path, candidate: Candidate, version_matches: bool
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    other = candidate.model_copy(update={"task_id": "owner__unaffected-1"})
    for task in [candidate, other]:
        queue.add(task)
        queue.finish(task.task_id, "environment_blocked", Path("/prior-evidence"), "prior failure")
    before = {row["task_id"]: row for row in queue.rows()}
    write_json(
        tmp_path / "environment-retry-scope.json",
        {
            "environment_implementation_sha256": "new" if version_matches else "different-version",
            "task_ids": [candidate.task_id],
        },
    )
    assert retry_changed_environments(queue, tmp_path, "new") == (1 if version_matches else 2)
    after = {row["task_id"]: row for row in queue.rows()}
    if version_matches:
        assert after[other.task_id] == before[other.task_id]
    assert after[candidate.task_id]["attempts"] == before[candidate.task_id]["attempts"]
    assert after[candidate.task_id]["result_path"] == "/prior-evidence"


def test_explicit_scoped_retry_only_resets_selected_unfinished_jobs(
    tmp_path: Path, candidate: Candidate
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    other = candidate.model_copy(update={"task_id": "owner__unaffected-1"})
    for task in [candidate, other]:
        queue.add(task)
        queue.finish(task.task_id, "environment_blocked", Path("/prior"), "prior")
    before = {row["task_id"]: row for row in queue.rows()}
    queue.retry_environments(set())
    assert {row["task_id"]: row for row in queue.rows()} == before
    queue.retry_environments({candidate.task_id})
    after = {row["task_id"]: row for row in queue.rows()}
    assert after[other.task_id] == before[other.task_id]
    assert after[candidate.task_id]["state"] == "pending"
    assert after[candidate.task_id]["attempts"] == before[candidate.task_id]["attempts"]


def test_legacy_full_code_receipt_does_not_replay_unchanged_dependency_failure(
    tmp_path: Path, candidate: Candidate
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    job = queue.claim()
    assert job is not None
    receipt = (
        tmp_path / "attempts" / candidate.task_id / str(job["attempts"]) / "environment-inputs.json"
    )
    write_json(
        receipt, {"sha256": environment_inputs_hash(tmp_path, candidate.task_id, "old-full-code")}
    )
    before = receipt.read_bytes()
    queue.finish(candidate.task_id, "environment_blocked", None, "missing dependency")
    assert (
        retry_changed_environments(
            queue, tmp_path, "environment-code", legacy_hashes=("old-full-code",)
        )
        == 0
    )
    assert receipt.read_bytes() == before
    write_json(
        tmp_path / "extra-dependencies" / (candidate.task_id + ".json"), ["required-package"]
    )
    assert (
        retry_changed_environments(
            queue, tmp_path, "environment-code", legacy_hashes=("old-full-code",)
        )
        == 1
    )


def test_conda_completion_changes_environment_inputs_and_holds_are_explicit(tmp_path: Path) -> None:
    runtime = tmp_path / "conda"
    write_json(tmp_path / "runtime-profiles/owner__repo-1.json", {"conda_repository": str(runtime)})
    before = environment_inputs_hash(tmp_path, "owner__repo-1", "code")
    write_json(runtime / "complete.json", {"archive_sha256": "prepared"})
    assert environment_inputs_hash(tmp_path, "owner__repo-1", "code") != before
    (tmp_path / "dependency-repair-gate.json").write_text(
        json.dumps(
            {
                "mode": "per_task",
                "runtime_blockers": [{"task_id": "owner__repo-1"}],
                "task_holds": [{"task_id": "owner__windows-2"}],
            }
        )
    )
    assert held_runtime_tasks(tmp_path) == {"owner__repo-1", "owner__windows-2"}
