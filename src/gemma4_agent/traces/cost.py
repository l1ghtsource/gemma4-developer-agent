from dataclasses import dataclass

from gemma4_agent.evaluation.l4_clock import L4Clock

UNCOUNTED_TOOLS = frozenset({"submit_patch", "get_status"})


@dataclass(frozen=True)
class BudgetLimits:
    l4_seconds: float = 330.0
    tool_calls: int = 40
    turns: int = 60
    context_tokens: int = 32768
    max_output_tokens: int = 8192


DEFAULT_LIMITS = BudgetLimits()


@dataclass(frozen=True)
class TraceCost:
    l4_seconds: float
    model_l4_seconds: float
    command_seconds: float
    tool_calls: int
    turns: int
    peak_prompt_tokens: int
    output_tokens: int
    compacted: bool
    summaries: int = 0


def counted_tool_calls(names: list[str]) -> int:
    return sum(name not in UNCOUNTED_TOOLS for name in names)


def trace_cost(
    usages: list[tuple[int, int]],
    tool_calls: int,
    command_seconds: float,
    *,
    summaries: int = 0,
) -> TraceCost:
    """Apply the team's sequential TP4 L4 fit to (prompt, completion) token pairs.

    `usages` lists every model call in order, summarization requests included: they add
    L4 time but are not agent turns.
    """
    if command_seconds < 0:
        raise ValueError("Negative command time")
    if not 0 <= summaries <= len(usages):
        raise ValueError("More summarization requests than model calls")
    clock = L4Clock()
    for prompt, output in usages:
        clock.record(prompt, output, 0.0)
    return TraceCost(
        l4_seconds=clock.model_l4_s + command_seconds,
        model_l4_seconds=clock.model_l4_s,
        command_seconds=command_seconds,
        tool_calls=tool_calls,
        turns=len(usages) - summaries,
        peak_prompt_tokens=max((prompt for prompt, _ in usages), default=0),
        output_tokens=sum(output for _, output in usages),
        compacted=summaries > 0,
        summaries=summaries,
    )


def budget_violations(cost: TraceCost, limits: BudgetLimits = DEFAULT_LIMITS) -> list[str]:
    checks = {
        "l4_seconds": cost.l4_seconds > limits.l4_seconds,
        "tool_calls": cost.tool_calls > limits.tool_calls,
        "turns": cost.turns > limits.turns,
        "context": cost.peak_prompt_tokens + limits.max_output_tokens > limits.context_tokens,
    }
    return [name for name, violated in checks.items() if violated]
