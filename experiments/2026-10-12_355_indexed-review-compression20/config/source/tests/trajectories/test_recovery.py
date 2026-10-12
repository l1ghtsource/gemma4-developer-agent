import json
from pathlib import Path

import pytest

from gemma4_agent.trajectories.contracts import digest, json_digest, write_json
from gemma4_agent.trajectories.recovery import finalize_cleanup_timeout, finish_task_checkpoint
from gemma4_agent.trajectories.sandbox import NativeSandbox


@pytest.mark.parametrize("prior_error", [None, "Earlier solver error"])
def test_cleanup_failure_still_writes_rejection_and_preserves_prior_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior_error: str | None
) -> None:
    sandbox = NativeSandbox("unix:///fixture.sock", "fixture")

    def fail() -> None:
        raise TimeoutError("Container cleanup timed out")

    monkeypatch.setattr(sandbox, "close", fail)
    monkeypatch.setattr("gemma4_agent.trajectories.recovery.time.monotonic", lambda: 12)
    result = {"accepted": True, "error": prior_error, "attempts": []}
    path = tmp_path / "result.json"
    finish_task_checkpoint(sandbox, result, path, 10)
    saved = json.loads(path.read_text())
    assert saved["accepted"] is False
    assert saved["candidate_accepted_before_cleanup"] is True
    assert saved["wall_s"] == 2
    assert saved["cleanup_error"] == "TimeoutError: Container cleanup timed out"
    assert saved["error"] == (prior_error or saved["cleanup_error"])


def test_successful_cleanup_preserves_candidate_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = NativeSandbox("unix:///fixture.sock", "fixture")
    monkeypatch.setattr(sandbox, "close", lambda: None)
    result = {"accepted": True}
    finish_task_checkpoint(sandbox, result, tmp_path / "result.json", 0)
    assert result["accepted"] is True
    assert "cleanup_error" not in result


@pytest.fixture
def incident(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    root, experiment = tmp_path / "collection", tmp_path / "experiment"
    root.mkdir()
    (root / "tasks.jsonl").write_text('{"instance_id":"finished"}\n{"instance_id":"failed"}\n')
    write_json(root / "config.json", {"tasks": 2})
    write_json(
        root / "manifest.json",
        {
            "tasks_sha256": digest(root / "tasks.jsonl"),
            "config_sha256": digest(root / "config.json"),
        },
    )
    write_json(root / "controller.json", {"pid": 42})
    write_json(
        root / "artifacts/finished/result.json", {"instance_id": "finished", "accepted": False}
    )
    directory = root / "artifacts/failed"
    write_json(
        directory / "judging/result.json",
        {"accepted": True, "selected_attempt": 0, "decision": {"reason": "Valid public check"}},
    )
    for i in [0, 1]:
        write_json(directory / f"teacher-{i}/solve.json", {"error": None})
    write_json(directory / "teacher-0/verification/result.json", {"passed": True})
    write_json(
        directory / "teacher-0/compressed-0/failure.json", {"error": "Rejected causal rationale"}
    )
    write_json(directory / "teacher-0/compressed-0/budget.json", {"passed": True})
    write_json(experiment / "run.json", {"cohort_root": str(root), "input_hashes": {}})
    registration = experiment / "registrations/finalize/registration.json"
    registration.parent.mkdir(parents=True)
    source = registration.parent / "source.txt"
    source.write_text("Pinned finalizer implementation")
    container = (
        "gemma4-teacher-"
        + json_digest([digest(root / "manifest.json")[:16], str(directory / "teacher-1")])[:22]
    )
    (experiment / "controller.log").write_text(
        f"sandbox.close()\nsubprocess.TimeoutExpired: Command '['docker', 'rm', '-f', '{container}']' timed out after30 seconds\n"
    )
    write_json(
        registration,
        {
            "schema": "teacher_cleanup_failure_finalization_v1",
            "instance_id": "failed",
            "teacher_attempt": 1,
            "controller_pid": 42,
            "run_sha256": digest(experiment / "run.json"),
            "manifest_sha256": digest(root / "manifest.json"),
            "source_hashes": {"source.txt": digest(source)},
            "container": container,
            "controller_log_sha256": digest(experiment / "controller.log"),
        },
    )

    def exited(pid: int, signal: int) -> None:
        assert pid == 42
        assert signal == 0
        raise ProcessLookupError

    monkeypatch.setattr("gemma4_agent.trajectories.recovery.os.kill", exited)
    return root, experiment, registration


def test_terminal_failure_preserves_existing_bytes_and_unknown_verification(
    incident: tuple[Path, Path, Path],
) -> None:
    root, experiment, registration = incident
    before = {p: digest(p) for p in root.rglob("*") if p.is_file()}
    result = finalize_cleanup_timeout(root, experiment, registration)
    assert result["accepted"] is False
    assert result["wall_s"] is None
    assert result["attempts"][0]["verified"] is True
    assert "verified" not in result["attempts"][1]
    assert result["attempts"][0]["compressions"][0]["error"] == "Rejected causal rationale"
    assert result["operational_finalization"]["rerun_or_new_inference"] is False
    assert all(digest(p) == expected for p, expected in before.items())
    with pytest.raises(ValueError, match="exactly the declared missing"):
        finalize_cleanup_timeout(root, experiment, registration)


@pytest.mark.parametrize(
    "path", ["controller.log", "run.json", "registrations/finalize/source.txt"]
)
def test_changed_incident_or_implementation_is_rejected(
    incident: tuple[Path, Path, Path], path: str
) -> None:
    root, experiment, registration = incident
    target = experiment / path
    target.write_text(target.read_text() + " ")
    with pytest.raises(ValueError, match="changed"):
        finalize_cleanup_timeout(root, experiment, registration)
    assert not (root / "artifacts/failed/result.json").exists()


def test_active_controller_is_never_finalized(
    incident: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, experiment, registration = incident
    monkeypatch.setattr("gemma4_agent.trajectories.recovery.os.kill", lambda *_: None)
    with pytest.raises(ValueError, match="controller to exit"):
        finalize_cleanup_timeout(root, experiment, registration)


@pytest.mark.parametrize(
    ("field", "value"), [("container", "foreign-container"), ("instance_id", "foreign-task")]
)
def test_failure_cannot_be_attributed_to_another_task(
    incident: tuple[Path, Path, Path], field: str, value: str
) -> None:
    root, experiment, registration = incident
    proof = json.loads(registration.read_text())
    proof[field] = value
    write_json(registration, proof)
    with pytest.raises(ValueError, match=r"declared missing|does not prove"):
        finalize_cleanup_timeout(root, experiment, registration)


def test_changed_task_input_is_rejected(incident: tuple[Path, Path, Path]) -> None:
    root, experiment, registration = incident
    (root / "tasks.jsonl").write_text('{"instance_id":"foreign"}\n')
    with pytest.raises(ValueError, match="cohort input changed"):
        finalize_cleanup_timeout(root, experiment, registration)
