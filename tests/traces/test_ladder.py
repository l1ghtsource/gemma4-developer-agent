import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.traces import ladder
from gemma4_agent.traces.cost import TraceCost, trace_cost
from gemma4_agent.traces.harness import Phase1Result
from gemma4_agent.traces.ladder import (
    best_unbounded,
    climb,
    counted_cost,
    hinted_sources,
    ladder_variants,
    native_reasons,
    replay_level,
)
from gemma4_agent.traces.replay import Acceptance
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory, load_trajectory
from tests.traces.tool_results import (
    BUDGET_EXCEEDED,
    EDIT_MISS,
    command_ok,
    edit_ok,
    ok,
    read_ok,
    submit_ok,
)

COMPACTED = Path(__file__).parent / "data" / "compacted_audit"

AuditWriter = Callable[[Path, list[dict[str, Any]]], None]


@pytest.fixture(autouse=True)
def in_process_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Locally defined stand-ins for replay_level cannot be pickled into a spawned child.
    monkeypatch.setattr(ladder, "run_isolated", lambda function, *args: function(*args))


def run(seconds: float, resolved: bool) -> dict[str, Any]:
    cost = trace_cost([], 0, seconds)
    return {"status": "rollout_done", "resolved": resolved, "cost": asdict(cost)}


def write_reading_audit(directory: Path, audit: AuditWriter, final_reasoning: str = "") -> None:
    """One agent turn that reads a file, then a final text."""
    system = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    read = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"filepath": "a.py"}'},
    }
    turn1 = {"role": "assistant", "content": None, "tool_calls": [read]}
    result = {"role": "tool", "tool_call_id": "c1", "content": "1 x"}
    final = {"role": "assistant", "content": "Done."}
    if final_reasoning:
        final["reasoning"] = final_reasoning
    audit(
        directory,
        [
            {"request": {"messages": system}, "message": turn1},
            {"request": {"messages": [*system, turn1, result]}, "message": final},
        ],
    )


Action = tuple[str, dict[str, Any], str]


def write_steps_audit(directory: Path, audit: AuditWriter, steps: list[list[Action]]) -> None:
    """One agent turn per step with its tool results, then a final text."""
    history: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    exchanges: list[dict[str, Any]] = []
    number = 0
    for actions in steps:
        calls, results = [], []
        for name, arguments, result in actions:
            number += 1
            function = {"name": name, "arguments": json.dumps(arguments)}
            calls.append({"id": f"c{number}", "type": "function", "function": function})
            results.append({"role": "tool", "tool_call_id": f"c{number}", "content": result})
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        exchanges.append({"request": {"messages": list(history)}, "message": message})
        history += [message, *results]
    final = {"role": "assistant", "content": "Done."}
    exchanges.append({"request": {"messages": list(history)}, "message": final})
    audit(directory, exchanges)


def phase1(error: str | None = None) -> dict[str, Any]:
    return {"clock_complete": True, "http_errors": [], "error": error}


def test_best_unbounded_prefers_the_cheapest_success() -> None:
    runs = {
        "bounded": run(10, True),
        "u1": run(500, True),
        "u2": run(300, True),
        "u3": run(100, False),
    }
    assert best_unbounded(runs) == "u2"
    assert best_unbounded({"bounded": run(10, True), "u1": run(5, False)}) is None


def test_best_unbounded_never_takes_a_hinted_run() -> None:
    runs = {
        "bounded": run(10, True),
        "u1": run(500, True),
        "h1a": run(1, True),
        "h2b": run(2, True),
        "u2": run(100, False),
    }
    assert best_unbounded(runs) == "u1"
    assert best_unbounded({"bounded": run(10, True), "h1a": run(1, True)}) is None


def test_hinted_sources_start_with_the_lowest_level_and_its_cheapest_run() -> None:
    runs = {
        "bounded": run(1, True),
        "u1": run(1, True),
        "h2a": run(50, True),
        "h1b": run(300, True),
        "h1a": run(400, True),
        "h3a": run(1, True),
        "h3b": run(5, False),
    }
    assert hinted_sources(runs) == ["h1b", "h1a", "h2a", "h3a"]
    assert hinted_sources({"u1": run(1, True), "h1a": run(1, False)}) == []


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
        "cost": asdict(trace_cost([(1000, 10)], 1, 1.0)),
        "phase1": {"clock_complete": False, "http_errors": ["x"], "error": None},
    }
    assert native_reasons(make_task(), record, tmp_path) == [
        "usage_incomplete",
        "http_sampling_error",
    ]
    record["phase1"] = phase1()
    assert native_reasons(make_task(), record, tmp_path) == []


@pytest.mark.parametrize(
    ("resolved", "cost", "clock_complete", "http_errors", "expected"),
    [
        (
            False,
            trace_cost([(30000, 11000)], 2, 10.0),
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
        (False, trace_cost([(1000, 10)], 1, 1.0), True, [], ["verify_failed"]),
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
        "phase1": {"clock_complete": clock_complete, "http_errors": http_errors, "error": None},
    }
    assert native_reasons(make_task(), record, tmp_path) == expected


def test_native_reasons_reject_a_final_reply_whose_reasoning_names_a_hidden_test(
    tmp_path: Path, audit: AuditWriter, make_task: Callable[..., TaskRecord]
) -> None:
    write_reading_audit(tmp_path, audit, final_reasoning="Now test_flags_none passes.")
    record = {
        "resolved": True,
        "cost": asdict(trace_cost([(1000, 10)], 1, 1.0)),
        "phase1": phase1(),
    }
    assert native_reasons(make_task(), record, tmp_path) == ["hidden_test_mention"]


def test_native_reasons_count_tool_calls_from_the_trajectory(
    tmp_path: Path, audit: AuditWriter, make_task: Callable[..., TaskRecord]
) -> None:
    reads = [("read_file", {"filepath": "a.py"}, read_ok("a.py", "x\n"))] * 41
    write_steps_audit(tmp_path, audit, [reads])
    saturated = trace_cost([(1000, 10)], 40, 1.0)
    record = {"resolved": True, "cost": asdict(saturated), "phase1": phase1()}
    assert native_reasons(make_task(), record, tmp_path) == ["budget_tool_calls"]


def test_counted_cost_takes_turns_and_summaries_from_the_audit() -> None:
    trajectory = load_trajectory(COMPACTED, "t", "bounded")
    recorded = trace_cost([*trajectory.usages, (3983, 612)], 40, 3.2)
    record = {"cost": asdict(replace(recorded, compacted=True))}
    assert (recorded.turns, recorded.summaries) == (14, 0)
    cost = counted_cost(record, trajectory)
    assert (cost.tool_calls, cost.turns, cost.summaries, cost.compacted) == (11, 13, 1, True)
    assert cost.l4_seconds == recorded.l4_seconds


def pilot_v1_record() -> dict[str, Any]:
    """A pilot-v1 rollout status: the summary call counted as a turn, no summaries field."""
    cost = asdict(trace_cost([(3171, 198)] * 14, 11, 3.2))
    cost.update(turns=14, compacted=True)
    del cost["summaries"]
    phase1 = {"clock_complete": True, "http_errors": [], "error": None}
    return {"resolved": True, "cost": cost, "phase1": phase1}


def test_a_compacted_bounded_run_is_accepted_natively(make_task: Callable[..., TaskRecord]) -> None:
    assert native_reasons(make_task(), pilot_v1_record(), COMPACTED) == []


def test_native_reasons_reject_harness_errors_and_exhausted_budgets(
    tmp_path: Path, audit: AuditWriter, make_task: Callable[..., TaskRecord]
) -> None:
    edit = {"filepath": "a.py", "old_string": "x", "new_string": "y"}
    write_steps_audit(
        tmp_path,
        audit,
        [
            [("read_file", {"filepath": "a.py"}, read_ok("a.py", "x\n"))],
            [("edit_file", edit, BUDGET_EXCEEDED)],
        ],
    )
    record = {
        "resolved": True,
        "cost": asdict(trace_cost([(1000, 10)], 2, 1.0)),
        "phase1": phase1("Agent exceeded tool call budget (40 calls)"),
    }
    assert native_reasons(make_task(), record, tmp_path) == [
        "harness_error",
        "action_failed:1:edit_file:BudgetExceeded",
    ]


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
    assert (outcome["status"], outcome["error"], outcome["sample"]) == (
        "ladder_error",
        "level_error",
        "u1",
    )
    assert [(a["sample"], a["level"], a["reasons"]) for a in outcome["attempts"]] == [
        ("u1", "L0", ["level_error: RuntimeError('replay failed')"]),
        ("u1", "L1", ["level_error: RuntimeError('replay failed')"]),
        ("u1", "L2", ["rewrite_failed: rewrite failed"]),
    ]


def rejecting(replayed: list[str]) -> Callable[..., Any]:
    """A run_isolated stand-in that records each replayed level and rejects it."""

    def reject(function: Callable[..., Any], *args: Any) -> Any:
        replayed.append(args[1])
        attempt = {"level": args[1], "reasons": ["verify_failed"], "cost": {}}
        return (
            Acceptance(False, ("verify_failed",)),
            trace_cost([], 0, 0.0),
            attempt,
        )

    return reject


def test_a_failed_rewrite_is_a_verdict_not_an_infrastructure_error(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "u1" / "audit", audit)

    def variants(*_: object) -> Iterator[tuple[str, Trajectory]]:
        yield "L0", Trajectory("t", "s", (Step("L0", "", (), ()),), "Done.")
        yield "L1", Trajectory("t", "s", (Step("L1", "", (), ()),), "Done.")
        raise ValueError("Truncated rewrite without a complete sentence")

    replayed: list[str] = []
    monkeypatch.setattr(ladder, "ladder_variants", variants)
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    outcome = climb(
        make_task(), tmp_path / "rollout", "u1", tmp_path / "work", tmp_path, 0, lambda _: ""
    )
    assert outcome["status"] == "not_fit"
    assert replayed == ["L0", "L1"]
    assert outcome["attempts"][-1] == {
        "sample": "u1",
        "level": "L2",
        "reasons": ["rewrite_failed: Truncated rewrite without a complete sentence"],
        "cost": None,
        "script_errors": [],
        "harness_error": None,
    }


def test_climb_replays_only_the_requested_levels(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "bounded" / "audit", audit)
    native = Trajectory("t", "s", (Step("native", "", (), ()),), "Done.")
    shortened = Trajectory("t", "s", (Step("short", "", (), ()),), "Done.")
    replayed: list[str] = []
    monkeypatch.setattr(
        ladder,
        "ladder_variants",
        lambda *_: iter([("L0", native), ("L1", native), ("L2", shortened)]),
    )
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    outcome = climb(
        make_task(),
        tmp_path / "rollout",
        "bounded",
        tmp_path / "work",
        tmp_path,
        0,
        lambda _: "",
        levels=("L1", "L2"),
    )
    # L1 equals the skipped L0, so replaying it would only re-judge the native run.
    assert replayed == ["L2"]
    assert [a["level"] for a in outcome["attempts"]] == ["L2"]


def test_climb_replays_a_requested_level_that_differs_from_the_skipped_one(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "bounded" / "audit", audit)
    native = Trajectory("t", "s", (Step("native", "", (), ()), Step("dead end", "", (), ())), "")
    pruned = Trajectory("t", "s", (Step("native", "", (), ()),), "Done.")
    shortened = Trajectory("t", "s", (Step("short", "", (), ()),), "Done.")
    replayed: list[str] = []
    monkeypatch.setattr(
        ladder,
        "ladder_variants",
        lambda *_: iter([("L0", native), ("L1", pruned), ("L2", shortened)]),
    )
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    climb(
        make_task(),
        tmp_path / "rollout",
        "bounded",
        tmp_path / "work",
        tmp_path,
        0,
        lambda _: "",
        levels=("L1", "L2"),
    )
    assert replayed == ["L1", "L2"]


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
        cost = trace_cost([], 0, 0.0)
        attempt = {"level": args[1], "reasons": ["verify_failed"]}
        return Acceptance(False, ("verify_failed",)), cost, attempt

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


READS = tuple(ToolCall(f"c{i}", "read_file", {"filepath": "a.py"}) for i in range(41))
MANY_TOOLS = Trajectory("t", "s", (Step("", "", READS, ("1",) * 41),), "Done.")
STATUS = Step("", "", (ToolCall("s", "get_status", {}),), (ok(),))
MANY_TURNS = Trajectory("t", "s", (STATUS,) * 60, "Done.")
FITS = Trajectory("t", "s", (Step("short", "", (), ()),), "Done.")


def test_climb_skips_a_source_whose_actions_exceed_the_budget(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "u1" / "audit", audit)
    replayed: list[str] = []
    shortened = Trajectory("t", "s", (Step("shorter", "", (), ()),), "Done.")
    monkeypatch.setattr(
        ladder,
        "ladder_variants",
        lambda *_: iter([("L0", MANY_TOOLS), ("L1", FITS), ("L2", shortened)]),
    )
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    outcome = climb(
        make_task(), tmp_path / "rollout", "u1", tmp_path / "work", tmp_path, 0, lambda _: ""
    )
    assert replayed == ["L1", "L2"]
    assert outcome["status"] == "not_fit"
    assert [(a["level"], a["reasons"], a["cost"]) for a in outcome["attempts"]] == [
        ("L0", ["budget_tool_calls"], None),
        ("L1", ["verify_failed"], {}),
        ("L2", ["verify_failed"], {}),
    ]


@pytest.mark.parametrize(
    ("source", "pruned", "expected"),
    [
        (FITS, MANY_TURNS, [("L0", ["verify_failed"]), ("L1", ["budget_turns"])]),
        (MANY_TOOLS, MANY_TOOLS, [("L0", ["budget_tool_calls"])]),
    ],
)
def test_climb_stops_when_the_pruned_actions_exceed_the_budget(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
    source: Trajectory,
    pruned: Trajectory,
    expected: list[tuple[str, list[str]]],
) -> None:
    write_reading_audit(tmp_path / "rollout" / "u1" / "audit", audit)
    built: list[str] = []

    def variants(*_: object) -> Iterator[tuple[str, Trajectory]]:
        yield "L0", source
        yield "L1", pruned
        built.append("L2")
        yield "L2", FITS

    monkeypatch.setattr(ladder, "ladder_variants", variants)
    monkeypatch.setattr(ladder, "run_isolated", rejecting([]))
    outcome = climb(
        make_task(), tmp_path / "rollout", "u1", tmp_path / "work", tmp_path, 0, lambda _: ""
    )
    assert built == []
    assert outcome["status"] == "not_fit"
    assert [(a["level"], a["reasons"]) for a in outcome["attempts"]] == expected


def test_replay_level_checks_replayed_actions_and_counts_their_tools(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = ToolCall("c1", "read_file", {"filepath": "a.py"})
    edit = ToolCall("c2", "edit_file", {"filepath": "a.py", "old_string": "x", "new_string": "y"})
    submit = ToolCall("c3", "submit_patch", {})
    variant = Trajectory(
        "t",
        "s",
        (
            Step("", "", (read,), (read_ok("a.py", "x\n"),)),
            Step("", "", (edit,), (edit_ok("a.py"),)),
            Step("", "", (submit,), (submit_ok(),)),
        ),
        "Done.",
    )
    seen: list[Path] = []

    async def fake_replay(*args: Any) -> tuple[Phase1Result, Any]:
        output = args[3]
        seen.append(output)
        write_steps_audit(
            output,
            audit,
            [
                [("read_file", read.arguments, read_ok("a.py", "x\n"))],
                [("edit_file", edit.arguments, EDIT_MISS)],
                [("submit_patch", {}, submit_ok())],
            ],
        )
        result = Phase1Result(
            patch="diff",
            error=None,
            tool_calls=40,
            model_calls=4,
            agent_virtual_s=20.0,
            model_l4_s=5.0,
            clock_complete=True,
            usages=((1000, 10),) * 4,
            http_errors=(),
        )
        return result, SimpleNamespace(complete=True, errors=[])

    monkeypatch.setattr(ladder, "replay", fake_replay)
    monkeypatch.setattr(ladder, "verify_patch", lambda *_: SimpleNamespace(resolved=True))
    verdict, cost, attempt = ladder.replay_level(
        make_task(), "L1", variant, tmp_path, tmp_path / "submission", 8600
    )
    assert seen == [tmp_path / "L1" / "audit"]
    assert verdict == Acceptance(False, ("action_failed:1:edit_file:FileEditError",))
    assert attempt["reasons"] == ["action_failed:1:edit_file:FileEditError"]
    assert cost.tool_calls == 2
    assert attempt["cost"]["tool_calls"] == 2


SUBMIT_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "submit_patch", "arguments": "{}"},
}
SUBMITTING = Trajectory(
    "t",
    "s",
    (Step("", "", (ToolCall("c1", "submit_patch", {}),), ('{"status": "ok"}',)),),
    "Done.",
)


def compacting_replay(
    audit: AuditWriter, summary: dict[str, Any], result: Phase1Result
) -> Callable[..., Any]:
    """A replay stand-in whose audit holds a submit, one summary and the closing text."""

    async def fake_replay(
        task: TaskRecord, trajectory: Trajectory, submission: Path, output: Path, port: int
    ) -> tuple[Phase1Result, Any]:
        audit(
            output,
            [
                {
                    "request": {"messages": []},
                    "message": {"role": "assistant", "tool_calls": [SUBMIT_CALL]},
                },
                {
                    "request": {"messages": [{"role": "user", "content": "summarize"}]},
                    "kind": "official_compaction",
                    "message": summary,
                },
                {
                    "request": {
                        "messages": [
                            {"role": "tool", "tool_call_id": "c1", "content": '{"status": "ok"}'}
                        ]
                    },
                    "message": {"role": "assistant", "content": "Done."},
                },
            ],
        )
        return result, SimpleNamespace(complete=True, errors=[])

    return fake_replay


@pytest.mark.parametrize(
    "summary",
    [
        {"role": "assistant", "content": "Then run test_flags_none."},
        {
            "role": "assistant",
            "content": "The patch is submitted.",
            "reasoning": "Mention that test_flags_none runs next.",
        },
    ],
)
def test_replay_level_judges_the_summaries_written_during_replay(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
    summary: dict[str, Any],
) -> None:
    result = Phase1Result("diff", None, 0, 3, 10.0, 9.0, True, ((100, 10), (50, 5), (120, 3)), ())
    monkeypatch.setattr(ladder, "replay", compacting_replay(audit, summary, result))
    monkeypatch.setattr(ladder, "verify_patch", lambda *_: SimpleNamespace(resolved=True))
    verdict, cost, _ = replay_level(make_task(), "L0", SUBMITTING, tmp_path, tmp_path, 0)
    assert verdict.reasons == ("hidden_test_mention",)
    assert (cost.turns, cost.summaries) == (2, 1)


def test_replay_level_rejects_a_clock_that_missed_a_summary(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = {"role": "assistant", "content": "The patch is submitted."}
    result = Phase1Result("diff", None, 0, 0, 10.0, 0.0, False, (), ())
    monkeypatch.setattr(ladder, "replay", compacting_replay(audit, summary, result))
    monkeypatch.setattr(ladder, "verify_patch", lambda *_: SimpleNamespace(resolved=True))
    verdict, cost, _ = replay_level(make_task(), "L0", SUBMITTING, tmp_path, tmp_path, 0)
    assert verdict.reasons == ("usage_incomplete",)
    assert (cost.turns, cost.summaries) == (0, 0)


def write_thinking_audit(
    directory: Path, audit: AuditWriter, thought: str, prompt: str = "task"
) -> None:
    """Replay audit of one command whose thought is given, then the closing text."""
    task_message = [{"role": "user", "content": prompt}]
    function = {"name": "run_command", "arguments": '{"command": "ls"}'}
    call = {"id": "c1", "type": "function", "function": function}
    turn = {
        "role": "assistant",
        "content": None,
        "reasoning_content": thought,
        "tool_calls": [call],
    }
    result = {"role": "tool", "tool_call_id": "c1", "content": command_ok("a.py")}
    audit(
        directory,
        [
            {"request": {"messages": task_message}, "message": turn},
            {
                "request": {"messages": [*task_message, turn, result]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )


LISTING = Trajectory(
    "t",
    "h1a",
    (
        Step(
            "Look.",
            "",
            (ToolCall("c1", "run_command", {"command": "ls"}),),
            (command_ok("a.py"),),
        ),
    ),
    "Done.",
)
HINT = "Check how flush_buffer is called before the stream closes."


def replayed_listing(
    tmp_path: Path,
    audit: AuditWriter,
    monkeypatch: pytest.MonkeyPatch,
    thought: str,
    prompt: str = "task",
) -> None:
    async def fake_replay(
        task: TaskRecord, trajectory: Trajectory, submission: Path, output: Path, port: int
    ) -> tuple[Phase1Result, Any]:
        write_thinking_audit(output, audit, thought, prompt)
        result = Phase1Result("diff", None, 1, 2, 10.0, 9.0, True, ((1000, 10), (1100, 10)), ())
        return result, SimpleNamespace(complete=True, errors=[])

    monkeypatch.setattr(ladder, "replay", fake_replay)
    monkeypatch.setattr(ladder, "verify_patch", lambda *_: SimpleNamespace(resolved=True))


def test_replay_level_rejects_a_replay_whose_thought_leaks_the_hint(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replayed_listing(tmp_path, audit, monkeypatch, "Start with flush_buffer.")
    verdict, _, attempt = replay_level(make_task(), "L0", LISTING, tmp_path, tmp_path, 0, HINT)
    assert verdict.reasons == ("hint_leak_token:step0:flush_buffer",)
    assert attempt["reasons"] == ["hint_leak_token:step0:flush_buffer"]


def test_replay_level_accepts_a_hint_free_replay_of_a_hinted_run(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replayed_listing(tmp_path, audit, monkeypatch, "List the files first.")
    verdict, _, _ = replay_level(make_task(), "L0", LISTING, tmp_path, tmp_path, 0, HINT)
    assert verdict.accepted


def test_replay_level_does_not_check_leakage_without_a_hint(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replayed_listing(tmp_path, audit, monkeypatch, "Start with flush_buffer, as the hint says.")
    verdict, _, _ = replay_level(make_task(), "L0", LISTING, tmp_path, tmp_path, 0)
    assert verdict.accepted


def test_climb_hands_the_hint_to_every_replayed_level_and_only_then(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "h1a" / "audit", audit)
    variants = [
        (level, Trajectory("t", "s", (Step(level, "", (), ()),), "Done."))
        for level in ("L0", "L1", "L2")
    ]
    seen: list[tuple[Any, ...]] = []

    def reject(function: Callable[..., Any], *args: Any) -> Any:
        seen.append(args)
        return rejecting([])(function, *args)

    monkeypatch.setattr(ladder, "ladder_variants", lambda *_: iter(variants))
    monkeypatch.setattr(ladder, "run_isolated", reject)
    task = make_task()
    climb(task, tmp_path / "rollout", "h1a", tmp_path / "w", tmp_path, 1, lambda _: "", hint=HINT)
    assert [args[-1] for args in seen] == [HINT] * 3
    assert all(len(args) == 7 for args in seen)


def test_replay_level_measures_hint_tokens_against_the_replayed_initial_prompt(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hint = "Edit `/workspace/pkgcore` for this."
    thought = "Open /workspace and look around."
    prompt = "Fix the issue. The repository is mounted at /workspace."
    replayed_listing(tmp_path, audit, monkeypatch, thought, prompt)
    verdict, _, _ = replay_level(make_task(), "L0", LISTING, tmp_path, tmp_path, 0, hint)
    assert verdict.accepted
    replayed_listing(tmp_path, audit, monkeypatch, thought, "Fix the issue.")
    verdict, _, _ = replay_level(make_task(), "L0", LISTING, tmp_path, tmp_path, 0, hint)
    assert verdict.reasons == ("hint_leak_token:step0:workspace",)


def leaky_step(thought: str) -> Step:
    call = ToolCall("c1", "run_command", {"command": "ls"})
    return Step(thought, "", (call,), (command_ok("a.py"),))


def test_climb_skips_the_replay_of_a_hinted_variant_that_refers_to_the_hint(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "h1a" / "audit", audit)
    leaky = leaky_step("Per the hint, look at parse.")
    variants = [
        ("L0", Trajectory("t", "s", (leaky, leaky_step("Then check.")), "Done.")),
        ("L1", Trajectory("t", "s", (leaky,), "Done.")),
        ("L2", Trajectory("t", "s", (leaky_step("List the files."),), "Done.")),
    ]
    replayed: list[str] = []
    monkeypatch.setattr(ladder, "ladder_variants", lambda *_: iter(variants))
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    outcome = climb(
        make_task(),
        tmp_path / "rollout",
        "h1a",
        tmp_path / "w",
        tmp_path,
        1,
        lambda _: "",
        hint=HINT,
    )
    assert replayed == ["L2"]
    assert outcome["status"] == "not_fit"
    assert [(a["level"], a["reasons"], a["cost"]) for a in outcome["attempts"]] == [
        ("L0", ["hint_leak_reference:step0"], None),
        ("L1", ["hint_leak_reference:step0"], None),
        ("L2", ["verify_failed"], {}),
    ]


@pytest.mark.parametrize(
    ("variant", "reasons"),
    [
        (
            Trajectory("t", "s", (leaky_step("Check."),), "Done as hinted."),
            ["hint_leak_reference:final"],
        ),
        (
            Trajectory(
                "t",
                "s",
                (
                    Step(
                        "",
                        "",
                        (ToolCall("c", "edit_file", {"new_string": "x = 1  # per the hint"}),),
                        ("{}",),
                    ),
                ),
                "Done.",
            ),
            ["hint_leak_reference:step0"],
        ),
    ],
)
def test_the_precheck_covers_the_closing_text_and_comments_in_arguments(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
    variant: Trajectory,
    reasons: list[str],
) -> None:
    write_reading_audit(tmp_path / "rollout" / "h1a" / "audit", audit)
    replayed: list[str] = []
    monkeypatch.setattr(ladder, "ladder_variants", lambda *_: iter([("L0", variant)]))
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    outcome = climb(
        make_task(),
        tmp_path / "rollout",
        "h1a",
        tmp_path / "w",
        tmp_path,
        1,
        lambda _: "",
        hint=HINT,
    )
    assert replayed == []
    assert [a["reasons"] for a in outcome["attempts"]] == [reasons]


def test_an_unhinted_variant_is_replayed_whatever_it_says(
    tmp_path: Path,
    audit: AuditWriter,
    make_task: Callable[..., TaskRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_reading_audit(tmp_path / "rollout" / "u1" / "audit", audit)
    chatty = Trajectory("t", "s", (leaky_step("The hint says so."),), "Done as hinted.")
    replayed: list[str] = []
    monkeypatch.setattr(ladder, "ladder_variants", lambda *_: iter([("L0", chatty)]))
    monkeypatch.setattr(ladder, "run_isolated", rejecting(replayed))
    climb(make_task(), tmp_path / "rollout", "u1", tmp_path / "w", tmp_path, 1, lambda _: "")
    assert replayed == ["L0"]
