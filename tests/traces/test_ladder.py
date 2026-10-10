from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.ladder import best_unbounded, ladder_variants, native_reasons
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory


def run(seconds: float, resolved: bool) -> dict[str, Any]:
    cost = trace_cost([], 0, seconds, compacted=False)
    return {"status": "rollout_done", "resolved": resolved, "cost": asdict(cost)}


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
    tmp_path: Path,
    audit: Callable[[Path, list[dict[str, Any]]], None],
    make_task: Callable[..., TaskRecord],
) -> None:
    system = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    read = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"filepath": "a.py"}'},
    }
    turn1 = {"role": "assistant", "content": None, "tool_calls": [read]}
    result = {"role": "tool", "tool_call_id": "c1", "content": "1 x"}
    audit(
        tmp_path,
        [
            {"request": {"messages": system}, "message": turn1},
            {
                "request": {"messages": [*system, turn1, result]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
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
