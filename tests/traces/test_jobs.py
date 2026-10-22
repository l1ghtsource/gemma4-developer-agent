import http.server
import json
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from gemma4_agent.traces import jobs as jobs_module
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.harness import BOUNDED, UNBOUNDED, Phase1Result
from gemma4_agent.traces.hints import HintRecord, write_hints_file
from gemma4_agent.traces.jobs import (
    Job,
    archive_previous_attempt,
    hint_reached_agent,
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


HINT = "The attempt changes the wrong place and never handles the case of missing keys."


def write_hint_file(campaign: Path, task: TaskRecord, **hints: str | None) -> None:
    write_hints_file(
        campaign / "hints.jsonl",
        [HintRecord(task.instance_id, level, text, 1, ()) for level, text in hints.items()],
    )


def hinted_rollout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskRecord,
    sample: str,
    *,
    renders_hint: bool = True,
) -> tuple[Job, list[dict[str, Any]], list[Any]]:
    """A rollout job whose run_phase1 and submission writer record what they were given.

    The stub audits one agent request whose prompt has a `## Hints:` section when the harness
    was given a hint and `renders_hint` is set.
    """
    write_tasks(tmp_path / "tasks.jsonl", [task])
    job = Job("rollout", task.instance_id, sample, 8600, tmp_path, tmp_path)
    phase1_calls: list[dict[str, Any]] = []
    profiles: list[Any] = []

    async def run_phase1(
        task: TaskRecord, submission: Path, output: Path, port: int, **kw: Any
    ) -> Any:
        phase1_calls.append(kw)
        prompt = "Fix the issue."
        if kw.get("hint") and renders_hint:
            prompt += "\n\n## Hints:\n" + kw["hint"].replace(" ", "\n")
        reply = {"role": "assistant", "content": "ok"}
        request = {"messages": [{"role": "user", "content": prompt}]}
        write_audit(output, [{"request": request, "message": reply}])
        return Phase1Result("patch", None, 2, 3, 30.0, 20.0, True, ((1000, 100),), ())

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)
    monkeypatch.setattr(
        jobs_module, "write_submission", lambda src, dst, profile: profiles.append(profile)
    )
    monkeypatch.setattr(jobs_module, "run_phase1", run_phase1)
    monkeypatch.setattr(jobs_module, "verify_patch", lambda *a: Verification(False, 1, (), "", {}))
    return job, phase1_calls, profiles


def test_a_hinted_rollout_gets_its_levels_hint_and_the_unbounded_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    write_hint_file(tmp_path, task, h1="Other hint.", h2=HINT)
    job, phase1_calls, profiles = hinted_rollout(tmp_path, monkeypatch, task, "h2b")
    record = run_job(job)
    assert record["status"] == "rollout_done"
    assert phase1_calls == [{"hint": HINT}]
    assert profiles == [UNBOUNDED]
    assert (record["hint_level"], record["hint"], record["profile"]) == ("h2", HINT, "unbounded")


def test_an_unhinted_rollout_is_run_without_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    write_hint_file(tmp_path, task, h1=HINT)
    job, phase1_calls, profiles = hinted_rollout(tmp_path, monkeypatch, task, "bounded")
    record = run_job(job)
    assert phase1_calls == [{}]
    assert profiles == [BOUNDED]
    assert "hint" not in record
    assert "hint_level" not in record


def test_a_hinted_rollout_whose_first_request_lacks_the_hint_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    write_hint_file(tmp_path, task, h2=HINT)
    job, _, _ = hinted_rollout(tmp_path, monkeypatch, task, "h2a", renders_hint=False)
    record = run_job(job)
    assert record["status"] == "rollout_error"
    assert "hint" in record["error"]
    assert pending([job], retry_errors=True) == [job]


def test_the_hint_check_compares_the_start_of_the_hint_and_ignores_whitespace(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    long_hint = "Handle the case where the key is missing.  " + "More words. " * 40
    request = {
        "messages": [
            {
                "role": "user",
                "content": "Task.\n## Hints:\nHandle the case\nwhere the key is missing. More wor [cut]",
            }
        ]
    }
    audit(tmp_path, [{"request": request, "message": {"role": "assistant", "content": "ok"}}])
    assert hint_reached_agent(tmp_path, long_hint)
    assert not hint_reached_agent(tmp_path, "A different hint that is not in the prompt at all.")


def test_the_hint_check_has_nothing_to_judge_without_an_agent_request(tmp_path: Path) -> None:
    write_audit(tmp_path, [])
    assert hint_reached_agent(tmp_path, HINT)


@pytest.mark.parametrize("hints", [{"h2": None}, {"h1": HINT}, {}])
def test_a_hinted_rollout_without_a_hint_is_a_retryable_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_task: Callable[..., TaskRecord],
    hints: dict[str, str | None],
) -> None:
    task = make_task()
    write_hint_file(tmp_path, task, **hints)
    job, phase1_calls, _ = hinted_rollout(tmp_path, monkeypatch, task, "h2a")
    record = run_job(job)
    assert record["status"] == "rollout_error"
    assert "h2" in record["error"]
    assert phase1_calls == []
    assert pending([job], retry_errors=True) == [job]


def hint_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: TaskRecord, answers: list[str]
) -> tuple[Job, list[list[dict[str, str]]]]:
    """A hints job over two unbounded rollouts whose writer answers from a script."""
    write_tasks(tmp_path / "tasks.jsonl", [task])
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    for sample, seconds, patch in (("u1", 300.0, "slow patch"), ("u2", 100.0, "fast patch")):
        status = {**rollout_status(seconds, False), "verification": {"failed_tests": ["t"]}}
        status["phase1"] = {"patch": patch}
        write_status(rollouts / sample, status)
    write_status(rollouts / "h1a", {**rollout_status(1.0, False), "phase1": {"patch": "hinted"}})
    prompts: list[list[dict[str, str]]] = []
    replies = iter(answers)

    def writer(port: int) -> Any:
        assert port == 8601

        def write(messages: list[dict[str, str]]) -> dict[str, Any]:
            prompts.append(messages)
            return {"message": {"content": next(replies)}, "finish_reason": "stop"}

        return write

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)
    monkeypatch.setattr(jobs_module, "gemma_hint_writer", writer)
    return Job("hints", task.instance_id, "all", 8601, tmp_path, tmp_path), prompts


def test_the_hints_job_writes_every_level_from_the_cheapest_failed_unbounded_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    job, prompts = hint_job(
        tmp_path, monkeypatch, task, [HINT, HINT + " Again.", "x" * 700, "x" * 700, "x" * 700]
    )
    record = run_job(job)
    assert record["status"] == "hints_done"
    assert record["failed_sample"] == "u2"
    assert [(item["level"], item["hint"] is not None) for item in record["records"]] == [
        ("h1", True),
        ("h2", True),
        ("h3", False),
    ]
    assert record["records"][2]["attempts"] == 3
    assert "fast patch" in prompts[0][1]["content"]
    assert "slow patch" not in prompts[0][1]["content"]
    assert "hinted" not in prompts[0][1]["content"]


def test_the_hints_job_is_a_server_stage_and_a_failing_writer_is_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    job, _ = hint_job(tmp_path, monkeypatch, task, [])
    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: False)
    assert run_job(job)["error"] == "server_unhealthy"

    def broken(port: int) -> Any:
        def write(messages: list[dict[str, str]]) -> dict[str, Any]:
            raise httpx.ConnectError("down")

        return write

    monkeypatch.setattr(jobs_module, "server_healthy", lambda port: True)
    monkeypatch.setattr(jobs_module, "gemma_hint_writer", broken)
    record = run_job(job)
    assert record["status"] == "hints_error"
    assert "ConnectError" in record["error"]
    assert pending([job], retry_errors=True) == [job]


def hinted_status(seconds: float, resolved: bool, level: str = "h1") -> dict[str, Any]:
    return {
        **rollout_status(seconds, resolved),
        "hint_level": level,
        "hint": f"{level} hint text",
    }


def hinted_ladder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskRecord,
    runs: dict[str, dict[str, Any]],
    outcomes: dict[str, str] | None = None,
    native: list[str] | None = None,
) -> tuple[Job, list[tuple[str, tuple[str, ...], str | None]]]:
    """A ladder job whose climbs record the source, its levels and the hint they were given."""
    job, _, _ = ladder_job(tmp_path, monkeypatch, task, runs, native or ["verify_failed"], outcomes)
    climbs: list[tuple[str, tuple[str, ...], str | None]] = []
    fake = jobs_module.climb

    def climb(*args: Any, hint: str | None = None, **kwargs: Any) -> dict[str, Any]:
        climbs.append((args[2], kwargs["levels"], hint))
        return fake(*args, **kwargs)

    monkeypatch.setattr(jobs_module, "climb", climb)
    return job, climbs


def test_a_task_only_hinted_runs_resolved_climbs_from_l0_with_the_lowest_level_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "u1": rollout_status(100.0, False),
        "h3a": hinted_status(10.0, True, "h3"),
        "h2a": hinted_status(50.0, True, "h2"),
        "h1b": hinted_status(300.0, True, "h1"),
        "h1a": hinted_status(400.0, True, "h1"),
    }
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs, {"h1b": "accepted"})
    monkeypatch.setattr(
        jobs_module, "native_reasons", lambda *_: pytest.fail("a hinted run is never native")
    )
    result = run_job(job)
    assert climbs == [("h1b", LEVEL_NAMES, "h1 hint text")]
    assert (result["status"], result["sample"], result["hint_level"]) == ("accepted", "h1b", "h1")
    assert result["cost_before"] == runs["h1b"]["cost"]
    assert result["audit"] == str(job.directory / "h1b" / "L0" / "audit")


def test_a_rejected_hinted_run_falls_through_to_the_next_resolved_hinted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "h1a": hinted_status(400.0, True, "h1"),
        "h1b": hinted_status(300.0, True, "h1"),
        "h2a": hinted_status(50.0, True, "h2"),
        "h2b": hinted_status(60.0, False, "h2"),
    }
    outcomes = {"h1b": "not_fit", "h1a": "not_fit", "h2a": "accepted"}
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs, outcomes)
    result = run_job(job)
    assert [(sample, hint) for sample, _, hint in climbs] == [
        ("h1b", "h1 hint text"),
        ("h1a", "h1 hint text"),
        ("h2a", "h2 hint text"),
    ]
    assert (result["status"], result["sample"], result["hint_level"]) == ("accepted", "h2a", "h2")
    assert [a["sample"] for a in result["attempts"]] == ["h1b", "h1a", "h2a"]
    assert result["cost_before"] == runs["h2a"]["cost"]


def test_every_hinted_run_rejected_is_not_fit_and_records_the_hint_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "h1a": hinted_status(400.0, True, "h1"),
        "h3b": hinted_status(50.0, True, "h3"),
    }
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs)
    result = run_job(job)
    assert [sample for sample, _, _ in climbs] == ["h1a", "h3b"]
    assert (result["status"], result["sample"], result["hint_level"]) == ("not_fit", "h3b", "h3")


def test_an_infrastructure_error_on_a_hinted_run_ends_the_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "h1a": hinted_status(400.0, True, "h1"),
        "h1b": hinted_status(300.0, True, "h1"),
    }
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs, {"h1b": "ladder_error"})
    result = run_job(job)
    assert [sample for sample, _, _ in climbs] == ["h1b"]
    assert (result["status"], result["hint_level"]) == ("ladder_error", "h1")


def test_a_resolved_unhinted_run_takes_precedence_over_hinted_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "u1": rollout_status(300.0, True),
        "h1a": hinted_status(1.0, True, "h1"),
    }
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs, {"u1": "not_fit"})
    result = run_job(job)
    assert climbs == [("u1", LEVEL_NAMES, None)]
    assert (result["status"], result["sample"]) == ("not_fit", "u1")
    assert "hint_level" not in result


def test_hinted_runs_never_make_a_task_unhinted_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    runs = {
        "bounded": rollout_status(100.0, False),
        "u1": rollout_status(100.0, False),
        "h1a": hinted_status(1.0, False, "h1"),
    }
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs)
    assert run_job(job)["status"] == "no_success"
    assert climbs == []


def test_a_hinted_run_without_its_recorded_hint_is_never_climbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    broken = {k: v for k, v in hinted_status(1.0, True, "h1").items() if k != "hint"}
    runs = {"bounded": rollout_status(100.0, False), "h1a": broken}
    job, climbs = hinted_ladder(tmp_path, monkeypatch, make_task(), runs)
    result = run_job(job)
    assert (result["status"], result["error"]) == ("ladder_error", "hint_missing")
    assert climbs == []


def test_the_ladder_waits_for_started_hinted_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    runs = {"bounded": rollout_status(100.0, False), "h1a": hinted_status(1.0, True, "h1")}
    job, _ = hinted_ladder(tmp_path, monkeypatch, task, runs, {"h1a": "accepted"})
    write_hint_file(tmp_path, task, h1="h1 hint text", h2=None, h3="h3 hint text")
    result = run_job(job)
    assert (result["status"], result["error"]) == ("ladder_error", "rollouts_incomplete")
    rollouts = tmp_path / "jobs" / "rollout" / task.instance_id
    for sample, level in (("h1b", "h1"), ("h3a", "h3"), ("h3b", "h3")):
        write_status(rollouts / sample, hinted_status(5.0, False, level))
        write_audit(rollouts / sample / "audit", [reading_turn()])
    assert run_job(job)["status"] == "accepted"
    write_status(rollouts / "h3b", {"status": "rollout_error"})
    assert run_job(job)["error"] == "rollouts_incomplete"


def test_hints_without_started_hinted_rollouts_leave_the_ladder_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_task: Callable[..., TaskRecord]
) -> None:
    task = make_task()
    runs = {"bounded": rollout_status(100.0, False), "u1": rollout_status(300.0, False)}
    job, _ = hinted_ladder(tmp_path, monkeypatch, task, runs)
    write_hint_file(tmp_path, task, h1="a hint", h2="another", h3=None)
    assert run_job(job)["status"] == "no_success"
