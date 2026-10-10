from pathlib import Path

import pytest

from gemma4_agent.traces.jobs import Job, read_status, run_job, server_healthy, write_status
from gemma4_agent.traces.pool import pending, run_pool
from tests.traces.conftest import build_task


def test_status_round_trip(tmp_path: Path) -> None:
    job = Job("gate", "t1", "all", 0, tmp_path, tmp_path)
    assert job.directory == tmp_path / "jobs" / "gate" / "t1" / "all"
    assert read_status(job.directory) is None
    write_status(job.directory, {"status": "gate_passed"})
    assert read_status(job.directory) == {"status": "gate_passed"}


def test_pending_skips_finished_jobs_and_optionally_retries_errors(tmp_path: Path) -> None:
    jobs = [Job("gate", f"t{i}", "all", 0, tmp_path, tmp_path) for i in range(3)]
    write_status(jobs[0].directory, {"status": "gate_passed"})
    write_status(jobs[1].directory, {"status": "gate_error"})
    assert pending(jobs) == [jobs[2]]
    assert pending(jobs, retry_errors=True) == [jobs[1], jobs[2]]


def test_run_pool_runs_every_job_in_child_processes() -> None:
    assert sorted(run_pool([3, 1, 2], str, max_workers=2)) == ["1", "2", "3"]


def test_run_job_records_an_unhealthy_server_as_a_retryable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.traces import jobs as jobs_module
    from gemma4_agent.traces.tasks import write_tasks

    task = build_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])
    job = Job("rollout", task.instance_id, "bounded", 8600, tmp_path, tmp_path)

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: False)
    monkeypatch.setattr(
        jobs_module,
        "_rollout",
        lambda j, t: (_ for _ in ()).throw(AssertionError("must not be called")),
    )

    result = run_job(job)
    assert result["status"] == "rollout_error"
    assert result["error"] == "server_unhealthy"
    status = read_status(job.directory)
    assert status is not None
    assert status["status"] == "rollout_error"
    assert pending([job], retry_errors=True) == [job]


def test_server_healthy_is_false_when_nothing_listens() -> None:
    assert server_healthy(1) is False
