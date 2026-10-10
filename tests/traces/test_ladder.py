from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces import ladder
from gemma4_agent.traces.cost import TraceCost, trace_cost
from gemma4_agent.traces.ladder import best_unbounded, climb, ladder_variants, native_reasons
from gemma4_agent.traces.replay import Acceptance
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

AuditWriter = Callable[[Path, list[dict[str, Any]]], None]


@pytest.fixture(autouse=True)
def in_process_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Locally defined stand-ins for replay_level cannot be pickled into a spawned child.
    monkeypatch.setattr(ladder, "run_isolated", lambda function, *args: function(*args))


def run(seconds: float, resolved: bool) -> dict[str, Any]:
    cost = trace_cost([], 0, seconds, compacted=False)
    return {"status": "rollout_done", "resolved": resolved, "cost": asdict(cost)}


def write_reading_audit(directory: Path, audit: AuditWriter) -> None:
    """One agent turn that reads a file, then a final text."""
    system = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    read = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"filepath": "a.py"}'},
    }
    turn1 = {"role": "assistant", "content": None, "tool_calls": [read]}
    result = {"role": "tool", "tool_call_id": "c1", "content": "1 x"}
    audit(
        directory,
        [
            {"request": {"messages": system}, "message": turn1},
            {
                "request": {"messages": [*system, turn1, result]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )


def test_best_unbounded_prefers_the_cheapest_success() -> None:
    runs = {
        "bounded": run(10, True),
        "u1": run(500, True),
        "u2": run(300, True),
        "u3": run(100, False),
    }
    assert best_unbounded(runs) == "u2"
    assert best_unbounded({"bounded": run(10, True), "u1": run(5, False)}) is None


def test_ladder_computes_l2_lazily() -> None:
    calls: list[str] = []
    step = Step("long thought", "", (ToolCall("c1", "submit_patch", {}),), ("{}",))
    source = Trajectory("t", "s", (step,), "Done.")

    def rewrite(_: object) -> str:
        calls.append("rewrite")
        return "short"

    variants = ladder_variants(source, "issue", rewrite)
    assert next(variants)[0] == "L0"
    assert next(variants)[0] == "L1"
    assert calls == []
    level, shortened = next(variants)
    assert (level, shortened.steps[0].reasoning, calls) == ("L2", "short", ["rewrite"])


def test_native_reasons_flag_incomplete_usage_and_sampling_errors(
    tmp_path: Path, audit: AuditWriter, make_task: Callable[..., TaskRecord]
) -> None:
    write_reading_audit(tmp_path, audit)
    record = {
        "resolved": True,
        "cost": asdict(trace_cost([(1000, 10)], 1, 1.0, compacted=False)),
        "phase1": {"clock_complete": False, "http_errors": ["x"]},
    }
    assert native_reasons(make_task(), record, tmp_path) == [
        "usage_incomplete",
        "http_sampling_error",
    ]
    record["phase1"] = {"clock_complete": True, "http_errors": []}
    assert native_reasons(make_task(), record, tmp_path) == []


@pytest.mark.parametrize(
    ("resolved", "cost", "clock_complete", "http_errors", "expected"),
    [
        (
            False,
            trace_cost([(30000, 11000)], 2, 10.0, compacted=False),
            False,
            ["x"],
            [
                "verify_failed",
                "budget_l4_seconds",
                "budget_context",
                "usage_incomplete",
                "http_sampling_error",
            ],
        ),
        (False, trace_cost([(1000, 10)], 1, 1.0, compacted=False), True, [], ["verify_failed"]),
        (
            True,
            trace_cost([(1000, 10)], 1, 1.0, compacted=True),
            True,
            [],
            ["budget_compaction"],
        ),
    ],
)
def test_native_reasons_follow_the_acceptance_order(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    resolved: bool,
    cost: TraceCost,
    clock_complete: bool,
    http_errors: list[str],
    expected: list[str],
) -> None:
    write_reading_audit(tmp_path, audit)
    record = {
        "resolved": resolved,
        "cost": asdict(cost),
        "phase1": {"clock_complete": clock_complete, "http_errors": http_errors},
    }
    assert native_reasons(make_task(), record, tmp_path) == expected


def test_climb_names_the_level_whose_generator_step_failed(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "u1" / "audit", audit)
    source = Trajectory("t", "s", (), "Done.")

    def broken_variants(*_: object) -> Iterator[tuple[str, Trajectory]]:
        yield "L0", source
        yield "L1", Trajectory("t", "s", (Step("", "", (), ()),), "Done.")
        raise ValueError("rewrite failed")

    def broken_replay(*_: object) -> None:
        raise RuntimeError("replay failed")

    monkeypatch.setattr(ladder, "ladder_variants", broken_variants)
    monkeypatch.setattr(ladder, "replay_level", broken_replay)
    outcome = climb(
        make_task(), tmp_path / "rollout", "u1", tmp_path / "work", tmp_path, 0, lambda _: ""
    )
    assert outcome["status"] == "not_fit"
    assert [(a["level"], a["reasons"]) for a in outcome["attempts"]] == [
        ("L0", ["level_error: RuntimeError('replay failed')"]),
        ("L1", ["level_error: RuntimeError('replay failed')"]),
        ("L2", ["level_error: ValueError('rewrite failed')"]),
    ]


def test_climb_replays_every_level_through_run_isolated(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "u1" / "audit", audit)
    variants = [
        (level, Trajectory("t", "s", (Step(level, "", (), ()),), "Done."))
        for level in ("L0", "L1", "L2")
    ]
    calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = []

    def record_and_reject(function: Callable[..., Any], *args: Any) -> Any:
        calls.append((function, args))
        cost = trace_cost([], 0, 0.0, compacted=False)
        return Acceptance(False, ("verify_failed",)), cost, {"level": args[1]}

    monkeypatch.setattr(ladder, "ladder_variants", lambda *_: iter(variants))
    monkeypatch.setattr(ladder, "run_isolated", record_and_reject)
    task = make_task()
    outcome = climb(
        task, tmp_path / "rollout", "u1", tmp_path / "work", tmp_path, 8600, lambda _: ""
    )
    assert outcome["status"] == "not_fit"
    assert [function for function, _ in calls] == [ladder.replay_level] * 3
    assert [args for _, args in calls] == [
        (task, level, variant, tmp_path / "work", tmp_path, 8600) for level, variant in variants
    ]
