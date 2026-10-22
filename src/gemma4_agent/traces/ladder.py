import asyncio
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import RewriteRequest, prune, shorten_reasoning
from gemma4_agent.traces.cost import (
    DEFAULT_LIMITS,
    BudgetLimits,
    TraceCost,
    counted_tool_calls,
    trace_cost,
)
from gemma4_agent.traces.hints import (
    hint_level,
    initial_prompt,
    is_hinted,
    is_unbounded,
    leakage_reasons,
    reference_reasons,
)
from gemma4_agent.traces.isolation import run_isolated
from gemma4_agent.traces.replay import (
    Acceptance,
    acceptance,
    action_failures,
    limit_failures,
    replay,
)
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory, load_trajectory
from gemma4_agent.traces.verify import verify_patch

LEVEL_NAMES = ("L0", "L1", "L2")
LAST_PRUNING_LEVEL = "L1"
LEVEL_ERROR = "level_error"


def ladder_variants(
    trajectory: Trajectory, problem_statement: str, rewrite: Callable[[RewriteRequest], str]
) -> Iterator[tuple[str, Trajectory]]:
    yield "L0", trajectory
    pruned = prune(trajectory)
    yield "L1", pruned
    yield "L2", shorten_reasoning(pruned, problem_statement, rewrite)


def counted_cost(run: dict[str, Any], trajectory: Trajectory) -> TraceCost:
    """The run's cost with calls, turns and summaries counted from its audit.

    The harness tool counter saturates at the budget, and pilot-v1 records counted the
    summarization request as a turn.
    """
    return replace(
        TraceCost(**run["cost"]),
        tool_calls=counted_tool_calls(trajectory.tool_names),
        turns=len(trajectory.usages),
        summaries=len(trajectory.summaries),
        compacted=bool(trajectory.summaries),
    )


def native_reasons(task: TaskRecord, run: dict[str, Any], audit: Path) -> list[str]:
    """Reasons the bounded run cannot be used without replay."""
    trajectory = load_trajectory(audit, task.instance_id, "bounded")
    verdict = acceptance(
        replay_complete=True,
        resolved=run["resolved"],
        cost=counted_cost(run, trajectory),
        trajectory=trajectory,
        test_patch=task.test_patch,
        usage_complete=run["phase1"]["clock_complete"],
        http_errors=tuple(run["phase1"]["http_errors"]),
        action_reasons=tuple(limit_failures(trajectory)),
    )
    harness = [] if run["phase1"]["error"] is None else ["harness_error"]
    return harness + list(verdict.reasons)


def best_unbounded(runs: dict[str, dict[str, Any]]) -> str | None:
    solved = [
        (TraceCost(**record["cost"]).l4_seconds, sample)
        for sample, record in runs.items()
        if is_unbounded(sample) and record["resolved"]
    ]
    return min(solved)[1] if solved else None


def hinted_sources(runs: dict[str, dict[str, Any]]) -> list[str]:
    """Resolved hinted runs: the lowest hint level first, the cheapest run first within a level."""
    return [
        sample
        for _, _, sample in sorted(
            (hint_level(sample), TraceCost(**record["cost"]).l4_seconds, sample)
            for sample, record in runs.items()
            if is_hinted(sample) and record["resolved"]
        )
    ]


def replay_level(
    task: TaskRecord,
    level: str,
    variant: Trajectory,
    workdir: Path,
    submission: Path,
    port: int,
    hint: str = "",
) -> tuple[Acceptance, TraceCost, dict[str, Any]]:
    """Replay one variant, verify its patch and judge it; also return the attempt record.

    The replay itself never sees a hint. A hinted source is additionally checked for leakage:
    the hint the source run was given must not show in the replayed thoughts, replies,
    summaries or tool-call arguments.
    """
    output = workdir / level
    result, model = asyncio.run(replay(task, variant, submission, output / "audit", port))
    verification = verify_patch(task, result.patch, output / "verify")
    replayed = load_trajectory(output / "audit", task.instance_id, variant.sample_id)
    # An incomplete clock may record fewer usages than the audit shows; acceptance rejects it then.
    cost = trace_cost(
        list(result.usages),
        counted_tool_calls(replayed.tool_names),
        result.command_seconds,
        summaries=min(len(replayed.summaries), len(result.usages)),
    )
    judged = replace(
        variant, summaries=replayed.summaries, summary_reasonings=replayed.summary_reasonings
    )
    verdict = acceptance(
        replay_complete=model.complete and result.error is None,
        resolved=verification.resolved,
        cost=cost,
        trajectory=judged,
        test_patch=task.test_patch,
        usage_complete=result.clock_complete,
        http_errors=result.http_errors,
        action_reasons=tuple(action_failures(variant, replayed)),
        leakage_reasons=tuple(
            leakage_reasons(
                replayed,
                hint,
                task.problem_statement,
                prompt=initial_prompt(output / "audit") if hint else None,
            )
        ),
    )
    attempt = {
        "level": level,
        "reasons": list(verdict.reasons),
        "cost": asdict(cost),
        "script_errors": model.errors,
        "harness_error": result.error,
    }
    return verdict, cost, attempt


def unreplayed(level: str, reasons: list[str]) -> dict[str, Any]:
    """The attempt record of a level that was not replayed."""
    return {
        "level": level,
        "reasons": reasons,
        "cost": None,
        "script_errors": [],
        "harness_error": None,
    }


def level_error(level: str, error: Exception) -> dict[str, Any]:
    return unreplayed(level, [f"{LEVEL_ERROR}: {error!r}"])


def action_budget_reasons(variant: Trajectory, limits: BudgetLimits = DEFAULT_LIMITS) -> list[str]:
    """Budgets the variant's own actions already exceed, so no replay can fit."""
    reasons = []
    if counted_tool_calls(variant.tool_names) > limits.tool_calls:
        reasons.append("budget_tool_calls")
    if len(variant.steps) + 1 > limits.turns:
        reasons.append("budget_turns")
    return reasons


def climb(
    task: TaskRecord,
    rollout_dir: Path,
    sample: str,
    workdir: Path,
    submission: Path,
    port: int,
    rewrite: Callable[[RewriteRequest], str],
    levels: tuple[str, ...] = LEVEL_NAMES,
    hint: str = "",
) -> dict[str, Any]:
    """Try the given levels of one successful run in order until a replay is accepted.

    `hint` is what a hinted source run was given; it only feeds the leakage check.
    """
    source = load_trajectory(rollout_dir / sample / "audit", task.instance_id, sample)
    attempts: list[dict[str, Any]] = []

    def record(attempt: dict[str, Any]) -> None:
        attempts.append({"sample": sample, **attempt})

    previous: Trajectory | None = None
    variants = ladder_variants(source, task.problem_statement, rewrite)
    yielded = 0
    while True:
        try:
            level, variant = next(variants)
        except StopIteration:
            break
        except Exception as error:
            # A generator that raised is exhausted, so no later level can follow.
            failed = LEVEL_NAMES[yielded] if yielded < len(LEVEL_NAMES) else "L?"
            if isinstance(error, ValueError):
                # An unusable rewrite is deterministic at temperature 0: a verdict, not a fault.
                record(unreplayed(failed, [f"rewrite_failed: {error}"]))
            else:
                record(level_error(failed, error))
            break
        yielded += 1
        # Skipped levels still count as seen: an identical later level adds nothing new.
        duplicate = previous is not None and variant.steps == previous.steps
        previous = variant
        if level not in levels:
            continue
        if budget := action_budget_reasons(variant):
            if not duplicate:
                record(unreplayed(level, budget))
            if level == LAST_PRUNING_LEVEL:
                # Later levels only rewrite thoughts, so their actions exceed the budget too.
                break
            continue
        if duplicate:
            continue
        if hint and (references := reference_reasons(variant)):
            # The replay would say the word hint again, and the leakage check would reject it.
            record(unreplayed(level, references))
            continue
        try:
            # One process per level: the harness patches the model client and clock process-wide.
            extra = (hint,) if hint else ()
            verdict, cost, attempt = run_isolated(
                replay_level, task, level, variant, workdir, submission, port, *extra
            )
        except Exception as error:
            record(level_error(level, error))
            continue
        record(attempt)
        if verdict.accepted:
            return {
                "status": "accepted",
                "level": level,
                "sample": sample,
                "audit": str(workdir / level / "audit"),
                "cost_after": asdict(cost),
                "attempts": attempts,
            }
    if any(reason.startswith(LEVEL_ERROR) for attempt in attempts for reason in attempt["reasons"]):
        # An infrastructure failure, not a verdict: keep the task retryable.
        return {
            "status": "ladder_error",
            "error": LEVEL_ERROR,
            "sample": sample,
            "attempts": attempts,
        }
    return {"status": "not_fit", "sample": sample, "attempts": attempts}
