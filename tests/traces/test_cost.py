import json
from dataclasses import asdict
from pathlib import Path

import pytest

from gemma4_agent.evaluation.l4_clock import L4Clock
from gemma4_agent.traces.cost import TraceCost, budget_violations, counted_tool_calls, trace_cost

COMPACTED = Path(__file__).parent / "data" / "compacted_audit"


def test_trace_cost_matches_team_clock() -> None:
    usages = [(5000, 400), (6200, 900), (3000, 100)]
    clock = L4Clock()
    for prompt, output in usages:
        clock.record(prompt, output, 1.0)
    cost = trace_cost(usages, 2, 12.5)
    assert cost.model_l4_seconds == pytest.approx(clock.model_l4_s)
    assert cost.l4_seconds == pytest.approx(clock.model_l4_s + 12.5)
    assert (cost.tool_calls, cost.turns, cost.peak_prompt_tokens, cost.output_tokens) == (
        2,
        3,
        6200,
        1400,
    )


def test_counted_tool_calls_skip_free_tools() -> None:
    assert counted_tool_calls(["read_file", "get_status", "edit_file", "submit_patch"]) == 2


def test_budget_violations_name_every_exceeded_limit() -> None:
    cost = trace_cost([(25000, 9000)], 41, 100.0)
    assert budget_violations(cost) == ["l4_seconds", "tool_calls", "context"]


def test_short_trace_fits() -> None:
    cost = trace_cost([(8000, 1500)] * 5, 10, 30.0)
    assert budget_violations(cost) == []


def test_negative_command_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="Negative command time"):
        trace_cost([], 0, -1.0)


def test_summarization_requests_add_time_but_not_turns() -> None:
    usages = [(3000, 100), (14544, 58), (3983, 612), (3171, 18)]
    plain = trace_cost(usages, 3, 2.0)
    compacted = trace_cost(usages, 3, 2.0, summaries=1)
    assert compacted.l4_seconds == plain.l4_seconds
    assert (compacted.turns, compacted.summaries, compacted.compacted) == (3, 1, True)
    assert (plain.turns, plain.summaries, plain.compacted) == (4, 0, False)


def test_compaction_is_not_a_budget_violation() -> None:
    assert budget_violations(trace_cost([(3000, 100), (3983, 612)], 1, 1.0, summaries=1)) == []


def test_more_summaries_than_model_calls_is_rejected() -> None:
    with pytest.raises(ValueError, match="summarization"):
        trace_cost([(10, 1)], 0, 0.0, summaries=2)


def test_a_cost_recorded_before_summaries_existed_still_loads() -> None:
    record = asdict(trace_cost([(10, 1)], 0, 0.0))
    del record["summaries"]
    assert TraceCost(**record).summaries == 0


def test_the_real_compacted_run_costs_what_the_harness_clock_measured() -> None:
    responses = [
        json.loads(line) for line in (COMPACTED / "http_responses.jsonl").read_text().splitlines()
    ]
    usages = [(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]) for r in responses]
    cost = trace_cost(usages, 11, 3.2126568779349327, summaries=1)
    assert cost.model_l4_seconds == pytest.approx(183.96496)
    assert cost.l4_seconds == pytest.approx(187.17761687793495)
    assert (cost.turns, cost.summaries, cost.peak_prompt_tokens) == (13, 1, 14544)
