import pytest

from gemma4_agent.evaluation.l4_clock import L4Clock
from gemma4_agent.traces.cost import budget_violations, counted_tool_calls, trace_cost


def test_trace_cost_matches_team_clock() -> None:
    usages = [(5000, 400), (6200, 900), (3000, 100)]
    clock = L4Clock()
    for prompt, output in usages:
        clock.record(prompt, output, 1.0)
    cost = trace_cost(usages, 2, 12.5, compacted=False)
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
    cost = trace_cost([(25000, 9000)], 41, 100.0, compacted=True)
    assert budget_violations(cost) == ["l4_seconds", "tool_calls", "context", "compaction"]


def test_short_trace_fits() -> None:
    cost = trace_cost([(8000, 1500)] * 5, 10, 30.0, compacted=False)
    assert budget_violations(cost) == []


def test_negative_command_time_is_rejected() -> None:
    with pytest.raises(ValueError, match="Negative command time"):
        trace_cost([], 0, -1.0, compacted=False)
