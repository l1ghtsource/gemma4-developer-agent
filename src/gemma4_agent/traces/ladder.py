import asyncio
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import RewriteRequest, prune, shorten_reasoning
from gemma4_agent.traces.cost import TraceCost, trace_cost
from gemma4_agent.traces.isolation import run_isolated
from gemma4_agent.traces.replay import Acceptance, acceptance, replay
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory, agent_exchanges, load_trajectory
from gemma4_agent.traces.verify import verify_patch

LEVEL_NAMES = ("L0", "L1", "L2")


def ladder_variants(
    trajectory: Trajectory, problem_statement: str, rewrite: Callable[[RewriteRequest], str]
) -> Iterator[tuple[str, Trajectory]]:
    yield "L0", trajectory
    pruned = prune(trajectory)
    yield "L1", pruned
    yield "L2", shorten_reasoning(pruned, problem_statement, rewrite)


def native_reasons(task: TaskRecord, run: dict[str, Any], audit: Path) -> list[str]:
    """Reasons the bounded run cannot be used without replay."""
    trajectory = load_trajectory(audit, task.instance_id, "bounded")
    verdict = acceptance(
        replay_complete=True,
        resolved=run["resolved"],
        cost=TraceCost(**run["cost"]),
        trajectory=trajectory,
        test_patch=task.test_patch,
        usage_complete=run["phase1"]["clock_complete"],
        http_errors=tuple(run["phase1"]["http_errors"]),
    )
    return list(verdict.reasons)


def best_unbounded(runs: dict[str, dict[str, Any]]) -> str | None:
    solved = [
        (TraceCost(**record["cost"]).l4_seconds, sample)
        for sample, record in runs.items()
        if sample != "bounded" and record["resolved"]
    ]
    return min(solved)[1] if solved else None


def replay_level(
    task: TaskRecord, level: str, variant: Trajectory, workdir: Path, submission: Path, port: int
) -> tuple[Acceptance, TraceCost, dict[str, Any]]:
    """Replay one variant, verify its patch and judge it; also return the attempt record."""
    output = workdir / level
    result, model = asyncio.run(replay(task, variant, submission, output / "audit", port))
    verification = verify_patch(task, result.patch, output / "verify")
    _, compacted = agent_exchanges(output / "audit")
    cost = trace_cost(
        list(result.usages), result.tool_calls, result.command_seconds, compacted=compacted
    )
    verdict = acceptance(
        replay_complete=model.complete and result.error is None,
        resolved=verification.resolved,
        cost=cost,
        trajectory=variant,
        test_patch=task.test_patch,
        usage_complete=result.clock_complete,
        http_errors=result.http_errors,
    )
    attempt = {
        "level": level,
        "reasons": list(verdict.reasons),
        "cost": asdict(cost),
        "script_errors": model.errors,
        "harness_error": result.error,
    }
    return verdict, cost, attempt


def level_error(level: str, error: Exception) -> dict[str, Any]:
    return {
        "level": level,
        "reasons": [f"level_error: {error!r}"],
        "cost": None,
        "script_errors": [],
        "harness_error": None,
    }


def climb(
    task: TaskRecord,
    rollout_dir: Path,
    sample: str,
    workdir: Path,
    submission: Path,
    port: int,
    rewrite: Callable[[RewriteRequest], str],
) -> dict[str, Any]:
    """Try L0, L1 and L2 of one successful run until a replay is accepted."""
    source = load_trajectory(rollout_dir / sample / "audit", task.instance_id, sample)
    attempts: list[dict[str, Any]] = []
    previous: Trajectory | None = None
    levels = ladder_variants(source, task.problem_statement, rewrite)
    yielded = 0
    while True:
        try:
            level, variant = next(levels)
        except StopIteration:
            break
        except Exception as error:
            # A generator that raised is exhausted, so no later level can follow.
            failed = LEVEL_NAMES[yielded] if yielded < len(LEVEL_NAMES) else "L?"
            attempts.append(level_error(failed, error))
            break
        yielded += 1
        if previous is not None and variant.steps == previous.steps:
            continue
        previous = variant
        try:
            # One process per level: the harness patches the model client and clock process-wide.
            verdict, cost, attempt = run_isolated(
                replay_level, task, level, variant, workdir, submission, port
            )
        except Exception as error:
            attempts.append(level_error(level, error))
            continue
        attempts.append(attempt)
        if verdict.accepted:
            return {
                "status": "accepted",
                "level": level,
                "sample": sample,
                "audit": str(workdir / level / "audit"),
                "cost_after": asdict(cost),
                "attempts": attempts,
            }
    return {"status": "not_fit", "sample": sample, "attempts": attempts}
