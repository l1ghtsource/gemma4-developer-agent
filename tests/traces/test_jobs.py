import http.server
import json
import os
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces import jobs as jobs_module
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.jobs import Job, read_status, run_job, server_healthy, write_status
from gemma4_agent.traces.pool import pending, run_pool
from gemma4_agent.traces.tasks import TaskRecord, write_tasks
from tests.traces.pool_workers import child_pid, crash, crash_on_two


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


def test_run_pool_isolates_a_crashing_worker() -> None:
    results = run_pool([1, 2, 3], crash_on_two, max_workers=2)
    successes = [r for r in results if isinstance(r, int)]
    failures = [r for r in results if isinstance(r, dict)]
    assert sorted(successes) == [10, 30]
    assert len(failures) == 1
    assert failures[0]["job"] == "2"
    assert failures[0]["status"] == "infrastructure_error"


def test_run_pool_records_a_crashed_job(tmp_path: Path) -> None:
    job = Job("gate", "t1", "all", 0, tmp_path, tmp_path)
    [record] = run_pool([job], crash, max_workers=1)
    assert record["status"] == "gate_error"
    assert record["error"].startswith("worker_failed:")
    assert read_status(job.directory) == record


def test_run_pool_runs_jobs_in_child_processes() -> None:
    pids = run_pool([1, 2], child_pid, max_workers=2)
    assert all(pid != os.getpid() for pid in pids)
    assert len(set(pids)) == 2


def test_run_job_records_an_unhealthy_server_as_a_retryable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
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


def test_server_healthy_ignores_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")

    class Handler(http.server.BaseHTTPRequestHandler):
        code = 200

        def do_GET(self) -> None:
            status = self.code if self.path == "/health" else 500
            self.send_response(status)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        assert server_healthy(port) is True
        Handler.code = 500
        assert server_healthy(port) is False
    finally:
        server.shutdown()


def test_run_job_detects_unhealthy_server_after_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])
    job = Job("rollout", task.instance_id, "bounded", 8600, tmp_path, tmp_path)

    call_count = [0]

    def server_health(port: int) -> bool:
        call_count[0] += 1
        return call_count[0] <= 1

    monkeypatch.setattr(jobs_module, "server_healthy", server_health)
    monkeypatch.setattr(jobs_module, "_rollout", lambda j, t: {"status": "rollout_done"})

    result = run_job(job)
    assert result["status"] == "rollout_error"
    assert result["error"] == "server_unhealthy_after_run"


def test_ladder_returns_error_when_rollouts_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)

    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])

    # No rollout directory
    job = Job("ladder", task.instance_id, "all", 8600, tmp_path, tmp_path)
    result = run_job(job)
    assert result["status"] == "ladder_error"
    assert result["error"] == "rollouts_incomplete"

    # Incomplete rollout (unfinished sample)
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    rollouts.mkdir(parents=True)
    write_status(rollouts / "bounded", {"status": "rollout_done", "resolved": True})
    write_status(rollouts / "u1", {"status": "rollout_error"})
    result = run_job(job)
    assert result["status"] == "ladder_error"
    assert result["error"] == "rollouts_incomplete"


def test_ladder_accepts_native_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)

    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])

    cost = asdict(trace_cost([(1000, 100)], 1, 5.0, compacted=False))
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    write_status(
        rollouts / "bounded",
        {
            "status": "rollout_done",
            "resolved": True,
            "cost": cost,
            "phase1": {"clock_complete": True, "http_errors": []},
        },
    )
    write_status(rollouts / "u1.attempt1", {"status": "rollout_error"})
    monkeypatch.setattr(jobs_module, "native_reasons", lambda task, run, audit: [])

    job = Job("ladder", task.instance_id, "all", 8600, tmp_path, tmp_path)
    result = run_job(job)
    assert result["status"] == "accepted"
    assert result["level"] == "native"
    assert result["sample"] == "bounded"
    assert result["cost_before"] == cost
    assert result["cost_after"] == cost
    assert result["audit"].endswith(f"rollout/{task.instance_id}/bounded/audit")


def test_server_healthy_is_false_when_nothing_listens() -> None:
    assert server_healthy(1) is False


def rollout_status(seconds: float, resolved: bool) -> dict[str, Any]:
    cost = asdict(trace_cost([(1000, 100)], 1, seconds, compacted=False))
    return {"status": "rollout_done", "resolved": resolved, "cost": cost, "phase1": {}}


def ladder_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskRecord,
    runs: dict[str, dict[str, Any]],
    native: list[str],
) -> tuple[Job, list[str]]:
    """A ladder job over recorded rollouts whose climb only records the chosen source."""
    write_tasks(tmp_path / "tasks.jsonl", [task])
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    for sample, status in runs.items():
        write_status(rollouts / sample, status)
    sources: list[str] = []

    def climb(task: TaskRecord, rollouts: Path, sample: str, *_: Any) -> dict[str, Any]:
        sources.append(sample)
        return {"status": "not_fit", "sample": sample, "attempts": []}

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)
    monkeypatch.setattr(jobs_module, "native_reasons", lambda task, run, audit: native)
    monkeypatch.setattr(jobs_module, "write_submission", lambda *_: None)
    monkeypatch.setattr(jobs_module, "climb", climb)
    return Job("ladder", task.instance_id, "all", 8600, tmp_path, tmp_path), sources


def test_a_resolved_bounded_run_that_is_not_native_is_the_ladder_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(400.0, True), "u1": rollout_status(100.0, True)}
    job, sources = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["budget_l4_seconds"])
    result = run_job(job)
    assert sources == ["bounded"]
    assert (result["status"], result["sample"]) == ("not_fit", "bounded")
    assert result["cost_before"] == runs["bounded"]["cost"]


def test_a_resolved_bounded_run_alone_is_never_no_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(400.0, True), "u1": rollout_status(100.0, False)}
    job, sources = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["budget_l4_seconds"])
    assert run_job(job)["status"] == "not_fit"
    assert sources == ["bounded"]


def test_without_a_resolved_bounded_run_the_cheapest_unbounded_run_is_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "u1": rollout_status(300.0, True),
        "u2": rollout_status(200.0, True),
    }
    job, sources = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    assert run_job(job)["sample"] == "u2"
    assert sources == ["u2"]


def test_no_resolved_run_is_no_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(100.0, False), "u1": rollout_status(300.0, False)}
    job, sources = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    assert run_job(job)["status"] == "no_success"
    assert sources == []


def test_ladder_waits_for_every_configured_rollout_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(100.0, False), "u1": rollout_status(300.0, True)}
    job, sources = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    (tmp_path / "rollout_samples.json").write_text(json.dumps({"unbounded_samples": 2}))
    result = run_job(job)
    assert (result["status"], result["error"]) == ("ladder_error", "rollouts_incomplete")
    assert sources == []
    rollouts = tmp_path / "jobs" / "rollout" / job.task_id
    write_status(rollouts / "u2.attempt1", rollout_status(50.0, True))
    assert run_job(job)["error"] == "rollouts_incomplete"
    write_status(rollouts / "u2", rollout_status(200.0, True))
    assert run_job(job)["sample"] == "u2"
