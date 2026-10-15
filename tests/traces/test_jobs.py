import http.server
import json
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces import jobs as jobs_module
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.harness import Phase1Result
from gemma4_agent.traces.jobs import (
    Job,
    archive_previous_attempt,
    read_status,
    rollout_samples,
    run_job,
    server_healthy,
    write_status,
)
from gemma4_agent.traces.ladder import LEVEL_NAMES
from gemma4_agent.traces.pool import pending, run_pool
from gemma4_agent.traces.tasks import TaskRecord, write_tasks
from gemma4_agent.traces.verify import Verification
from tests.traces.conftest import write_audit
from tests.traces.pool_workers import child_pid, crash, crash_on_two


def test_status_round_trip(tmp_path: Path) -> None:
    job = Job("gate", "t1", "all", 0, tmp_path, tmp_path)
    assert job.directory == tmp_path / "jobs" / "gate" / "t1" / "all"
    assert read_status(job.directory) is None
    write_status(job.directory, {"status": "gate_passed"})
    assert read_status(job.directory) == {"status": "gate_passed"}


def test_rollout_samples_include_the_bounded_run_unless_asked_otherwise() -> None:
    assert rollout_samples(2) == ["bounded", "u1", "u2"]
    assert rollout_samples(2, bounded=True) == ["bounded", "u1", "u2"]
    assert rollout_samples(2, bounded=False) == ["u1", "u2"]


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


def test_each_rerun_moves_the_previous_job_directory_to_a_numbered_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])
    job = Job("rollout", task.instance_id, "bounded", 8600, tmp_path, tmp_path)
    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: False)
    for attempt in ("first", "second", "third"):
        run_job(job)
        (job.directory / "marker").write_text(attempt)
    siblings = job.directory.parent
    assert (siblings / "bounded.attempt1" / "marker").read_text() == "first"
    assert (siblings / "bounded.attempt2" / "marker").read_text() == "second"
    assert (job.directory / "marker").read_text() == "third"
    assert not (siblings / "bounded.attempt3").exists()
    assert read_status(job.directory) is not None


def test_archiving_a_missing_job_directory_does_nothing(tmp_path: Path) -> None:
    archive_previous_attempt(tmp_path / "absent")
    assert list(tmp_path.iterdir()) == []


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


def rollout_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskRecord,
    audit: Callable[[Path, list[dict[str, Any]]], None],
    kinds: tuple[str, ...],
    usages: tuple[tuple[int, int], ...],
    clock_complete: bool = True,
) -> dict[str, Any]:
    """The recorded cost of a rollout whose audit holds one exchange of each kind."""
    write_tasks(tmp_path / "tasks.jsonl", [task])
    job = Job("rollout", task.instance_id, "bounded", 8600, tmp_path, tmp_path)
    messages = [{"role": "user", "content": "task"}]
    reply = {"role": "assistant", "content": "ok"}
    exchanges = [{"request": {"messages": messages}, "message": reply, "kind": k} for k in kinds]

    async def run_phase1(task: TaskRecord, submission: Path, output: Path, port: int) -> Any:
        audit(output, exchanges)
        return Phase1Result("patch", None, 2, 3, 30.0, 20.0, clock_complete, usages, ())

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)
    monkeypatch.setattr(jobs_module, "write_submission", lambda *args: None)
    monkeypatch.setattr(jobs_module, "run_phase1", run_phase1)
    monkeypatch.setattr(
        jobs_module, "verify_patch", lambda *args: Verification(True, 0, (), "", {})
    )
    record = run_job(job)
    assert record["status"] == "rollout_done"
    return record["cost"]


def test_rollout_counts_summarization_requests_as_model_time_not_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_task: Callable[..., TaskRecord],
    audit: Callable[[Path, list[dict[str, Any]]], None],
) -> None:
    usages = ((3000, 100), (14544, 58), (3983, 612))
    kinds = ("agent", "official_compaction", "agent")
    cost = rollout_cost(tmp_path, monkeypatch, make_task(), audit, kinds, usages)
    expected = trace_cost(list(usages), 2, 10.0)
    assert (cost["turns"], cost["summaries"], cost["compacted"]) == (2, 1, True)
    assert cost["l4_seconds"] == expected.l4_seconds


def test_rollout_with_fewer_usages_than_summaries_is_recorded_not_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_task: Callable[..., TaskRecord],
    audit: Callable[[Path, list[dict[str, Any]]], None],
) -> None:
    kinds = ("agent", "official_compaction", "official_compaction")
    cost = rollout_cost(
        tmp_path, monkeypatch, make_task(), audit, kinds, ((3000, 100),), clock_complete=False
    )
    assert (cost["turns"], cost["summaries"]) == (0, 1)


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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_task: Callable[..., TaskRecord],
    audit: Callable[[Path, list[dict[str, Any]]], None],
) -> None:
    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)

    task = make_task()
    write_tasks(tmp_path / "tasks.jsonl", [task])

    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    write_status(
        rollouts / "bounded",
        {
            "status": "rollout_done",
            "resolved": True,
            "cost": cost,
            "phase1": {"clock_complete": True, "http_errors": [], "error": None},
        },
    )
    calls = [
        {"id": f"c{name}", "type": "function", "function": {"name": name, "arguments": "{}"}}
        for name in ("read_file", "run_command", "submit_patch")
    ]
    user = [{"role": "user", "content": "task"}]
    turn = {"role": "assistant", "content": None, "tool_calls": calls}
    audit(
        rollouts / "bounded" / "audit",
        [
            {"request": {"messages": user}, "message": turn},
            {
                "request": {"messages": [*user, turn]},
                "message": {"role": "assistant", "content": "ok"},
            },
        ],
    )
    write_status(rollouts / "u1.attempt1", {"status": "rollout_error"})
    monkeypatch.setattr(jobs_module, "native_reasons", lambda task, run, audit: [])

    job = Job("ladder", task.instance_id, "all", 8600, tmp_path, tmp_path)
    result = run_job(job)
    counted = {**cost, "tool_calls": 2, "turns": 2}
    assert result["status"] == "accepted"
    assert result["level"] == "native"
    assert result["sample"] == "bounded"
    assert result["cost_before"] == counted
    assert result["cost_after"] == counted
    assert result["audit"].endswith(f"rollout/{task.instance_id}/bounded/audit")


def test_server_healthy_is_false_when_nothing_listens() -> None:
    assert server_healthy(1) is False


def rollout_status(seconds: float, resolved: bool) -> dict[str, Any]:
    cost = asdict(trace_cost([(1000, 100)], 1, seconds))
    return {"status": "rollout_done", "resolved": resolved, "cost": cost, "phase1": {}}


Climb = tuple[str, Path, tuple[str, ...]]


def reading_turn(kind: str = "agent") -> dict[str, Any]:
    """One audited exchange whose answer is a single read_file call."""
    call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return {
        "request": {"messages": [{"role": "user", "content": "task"}]},
        "message": message,
        "kind": kind,
    }


def ladder_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskRecord,
    runs: dict[str, dict[str, Any]],
    native: list[str],
    outcomes: dict[str, str] | None = None,
) -> tuple[Job, list[str], list[Climb]]:
    """A ladder job over recorded rollouts whose climb records each source and its outcome."""
    write_tasks(tmp_path / "tasks.jsonl", [task])
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    for sample, status in runs.items():
        write_status(rollouts / sample, status)
        write_audit(rollouts / sample / "audit", [reading_turn()])
    sources: list[str] = []
    climbs: list[Climb] = []

    def climb(
        task: TaskRecord,
        rollouts: Path,
        sample: str,
        workdir: Path,
        submission: Path,
        port: int,
        rewrite: Any,
        levels: tuple[str, ...] = LEVEL_NAMES,
    ) -> dict[str, Any]:
        sources.append(sample)
        climbs.append((sample, workdir, levels))
        status = (outcomes or {}).get(sample, "not_fit")
        attempts = [{"sample": sample, "level": levels[0], "reasons": [status]}]
        record = {"status": status, "sample": sample, "attempts": attempts}
        if status == "accepted":
            after = asdict(trace_cost([(500, 50)], 1, 1.0))
            audit = str(workdir / levels[0] / "audit")
            record.update(level=levels[0], audit=audit, cost_after=after)
        if status == "ladder_error":
            record["error"] = "level_error"
        return record

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)
    monkeypatch.setattr(jobs_module, "native_reasons", lambda task, run, audit: native)
    monkeypatch.setattr(jobs_module, "write_submission", lambda *_: None)
    monkeypatch.setattr(jobs_module, "climb", climb)
    return Job("ladder", task.instance_id, "all", 8600, tmp_path, tmp_path), sources, climbs


def test_a_bounded_source_that_does_not_fit_is_followed_by_the_best_unbounded_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(400.0, True),
        "u1": rollout_status(300.0, True),
        "u2": rollout_status(100.0, True),
    }
    job, _, climbs = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["budget_l4_seconds"])
    result = run_job(job)
    assert climbs == [
        ("bounded", job.directory / "bounded", ("L1", "L2")),
        ("u2", job.directory / "u2", LEVEL_NAMES),
    ]
    assert (result["status"], result["sample"]) == ("not_fit", "u2")
    assert [(a["sample"], a["level"]) for a in result["attempts"]] == [
        ("bounded", "L1"),
        ("u2", "L0"),
    ]
    assert result["cost_before"] == runs["u2"]["cost"]


def test_an_accepted_unbounded_source_after_the_bounded_one_is_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(400.0, True), "u1": rollout_status(100.0, True)}
    job, sources, _ = ladder_job(
        tmp_path, monkeypatch, make_task(), runs, ["budget_l4_seconds"], {"u1": "accepted"}
    )
    result = run_job(job)
    assert sources == ["bounded", "u1"]
    assert (result["status"], result["sample"], result["level"]) == ("accepted", "u1", "L0")
    assert result["audit"] == str(job.directory / "u1" / "L0" / "audit")
    assert result["cost_before"] == runs["u1"]["cost"]
    assert [a["sample"] for a in result["attempts"]] == ["bounded", "u1"]


@pytest.mark.parametrize("outcome", ["accepted", "ladder_error"])
def test_a_bounded_source_that_is_accepted_or_failed_ends_the_ladder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_task: Callable[..., TaskRecord],
    outcome: str,
) -> None:
    runs = {"bounded": rollout_status(400.0, True), "u1": rollout_status(100.0, True)}
    job, sources, _ = ladder_job(
        tmp_path, monkeypatch, make_task(), runs, ["budget_l4_seconds"], {"bounded": outcome}
    )
    result = run_job(job)
    assert sources == ["bounded"]
    assert (result["status"], result["sample"]) == (outcome, "bounded")
    assert result["cost_before"] == runs["bounded"]["cost"]


def test_the_ladder_source_cost_is_counted_from_its_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_task: Callable[..., TaskRecord],
    audit: Callable[[Path, list[dict[str, Any]]], None],
) -> None:
    # pilot-v1 counted the summarization request as a turn and saturated the tool counter.
    usages = [(3000, 100), (14544, 58), (3983, 612)]
    recorded = replace(trace_cost(usages, 40, 2.0), compacted=True)
    legacy = asdict(recorded)
    del legacy["summaries"]
    runs = {
        "bounded": rollout_status(100.0, False),
        "u1": {"status": "rollout_done", "resolved": True, "cost": legacy, "phase1": {}},
    }
    job, _, _ = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    source = tmp_path / "jobs" / "rollout" / job.task_id / "u1" / "audit"
    audit(source, [reading_turn(), reading_turn("official_compaction"), reading_turn()])
    cost_before = run_job(job)["cost_before"]
    assert recorded.turns == 3
    assert (cost_before["turns"], cost_before["summaries"], cost_before["compacted"]) == (
        2,
        1,
        True,
    )
    assert (cost_before["tool_calls"], cost_before["l4_seconds"]) == (2, recorded.l4_seconds)


def test_a_resolved_bounded_run_alone_is_never_no_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(400.0, True), "u1": rollout_status(100.0, False)}
    job, sources, _ = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["budget_l4_seconds"])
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
    job, sources, _ = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    assert run_job(job)["sample"] == "u2"
    assert sources == ["u2"]


def test_no_resolved_run_is_no_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(100.0, False), "u1": rollout_status(300.0, False)}
    job, sources, _ = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    assert run_job(job)["status"] == "no_success"
    assert sources == []


def test_ladder_waits_for_every_configured_rollout_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {"bounded": rollout_status(100.0, False), "u1": rollout_status(300.0, True)}
    job, sources, _ = ladder_job(tmp_path, monkeypatch, make_task(), runs, ["verify_failed"])
    (tmp_path / "rollout_samples.json").write_text(json.dumps({"unbounded_samples": 2}))
    result = run_job(job)
    assert (result["status"], result["error"]) == ("ladder_error", "rollouts_incomplete")
    assert sources == []
    rollouts = tmp_path / "jobs" / "rollout" / job.task_id
    write_status(rollouts / "u2.attempt1", rollout_status(50.0, True))
    assert run_job(job)["error"] == "rollouts_incomplete"
    write_status(rollouts / "u2", rollout_status(200.0, True))
    write_audit(rollouts / "u2" / "audit", [reading_turn()])
    assert run_job(job)["sample"] == "u2"
