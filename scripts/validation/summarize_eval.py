#!/usr/bin/env python3
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NotRequired, TypedDict

OUTCOMES = {"pass", "fail", "no_patch", "invalid_patch", "timeout", "env_error", "agent_error"}


class EvaluationRow(TypedDict):
    instance_id: str
    repo: str
    seed: int | None
    replicate_id: NotRequired[int]
    resolved: bool
    outcome: str
    env_healthy: bool
    agent_wall_s: float
    setup_wall_s: float
    n_tool_calls: int | float


class TaskHealth(TypedDict):
    repo: str
    env_healthy: bool


class HealthManifest(TypedDict):
    tasks: dict[str, TaskHealth]


def quantile(values: Sequence[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(
    rows: list[EvaluationRow],
    ids: list[str],
    seeds: list[int],
    diagnostic_repos: Sequence[str] = (),
    health_manifest: HealthManifest | None = None,
    *,
    replicates: list[int] | None = None,
) -> dict[str, Any]:
    units = replicates if replicates is not None else seeds
    key_name = "replicate_id" if replicates is not None else "seed"
    if seeds and replicates is not None:
        raise ValueError("Choose seeded observations or unseeded replicates, not both")
    if not ids or len(ids) != len(set(ids)) or not units or len(units) != len(set(units)):
        raise ValueError("IDs and observation units must be nonempty and unique")
    expected = {(iid, unit) for iid in ids for unit in units}
    seen = set()
    repos = {}
    for row in rows:
        if replicates is not None and row["seed"] is not None:
            raise ValueError("Unseeded replicate cannot claim a fixed seed")
        key = (row["instance_id"], row.get(key_name))
        if key not in expected or key in seen:
            raise ValueError(f"Duplicate or unplanned task/seed: {key}")
        seen.add(key)
        if row["outcome"] not in OUTCOMES:
            raise ValueError("Unknown outcome")
        if not isinstance(row["resolved"], bool) or row["resolved"] != (row["outcome"] == "pass"):
            raise ValueError("resolved/outcome conflict")
        if not isinstance(row["env_healthy"], bool):
            raise ValueError("Missing boolean environment health result")
        if health_manifest is not None:
            expected_health = health_manifest["tasks"].get(row["instance_id"])
            if (
                expected_health is None
                or expected_health.get("env_healthy") != row["env_healthy"]
                or expected_health.get("repo") != row["repo"]
            ):
                raise ValueError("Row differs from frozen health manifest")
        for field in ("agent_wall_s", "setup_wall_s", "n_tool_calls"):
            value = row[field]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Invalid {field}")
        if int(row["n_tool_calls"]) != row["n_tool_calls"]:
            raise ValueError("Tool call count must be integral")
        if not isinstance(row["repo"], str) or not row["repo"]:
            raise ValueError("Missing repo")
        if row["instance_id"] in repos and repos[row["instance_id"]] != row["repo"]:
            raise ValueError("Repo changed across seeds")
        repos[row["instance_id"]] = row["repo"]
    if seen != expected:
        raise ValueError(
            f"Incomplete run: {len(expected - seen)} task/seed rows missing; do not promote"
        )
    n = len(rows)
    healthy = [r for r in rows if r["env_healthy"]]
    solved = sum(r["resolved"] for r in rows)
    healthy_solved = sum(r["resolved"] for r in healthy)
    wall = [r["agent_wall_s"] for r in rows]
    by_seed = {}
    by_repo = defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)
    for seed in units:
        run = [r for r in rows if r.get(key_name) == seed]
        by_seed[str(seed)] = {
            "n_eval": len(run),
            "n_solved": sum(r["resolved"] for r in run),
            "resolve_rate_all": sum(r["resolved"] for r in run) / len(run),
            "sum_setup_plus_agent_wall_s": sum(r["setup_wall_s"] + r["agent_wall_s"] for r in run),
        }
    repo_rates = {
        repo: {
            "n_tasks": len({r["instance_id"] for r in run}),
            "n_eval": len(run),
            "resolve_rate_all": sum(r["resolved"] for r in run) / len(run),
        }
        for repo, run in sorted(by_repo.items())
    }
    robust_repo_rates = [v["resolve_rate_all"] for v in repo_rates.values() if v["n_tasks"] >= 5]
    macro_rates = [
        v["resolve_rate_all"] for repo, v in repo_rates.items() if repo not in diagnostic_repos
    ]
    return {
        "n_tasks": len(ids),
        "n_eval": n,
        "n_solved": solved,
        "resolve_rate_all": solved / n,
        "n_env_healthy": len(healthy),
        "n_health_mask_excluded": n - len(healthy),
        "n_env_error": sum(r["outcome"] == "env_error" for r in rows),
        "resolve_rate_healthy": healthy_solved / len(healthy) if healthy else None,
        "resolve_rate_macro_repos": statistics.mean(macro_rates) if macro_rates else None,
        "diagnostic_only_repos": list(diagnostic_repos),
        "resolve_rate_macro_repos_min5": statistics.mean(robust_repo_rates)
        if robust_repo_rates
        else None,
        "outcome_counts": dict(sorted(Counter(r["outcome"] for r in rows).items())),
        "mean_agent_wall_s": statistics.mean(wall),
        "median_agent_wall_s": statistics.median(wall),
        "p90_agent_wall_s": quantile(wall, 0.9),
        "p95_agent_wall_s": quantile(wall, 0.95),
        "max_agent_wall_s": max(wall),
        "mean_tool_calls": statistics.mean(r["n_tool_calls"] for r in rows),
        "seeds": seeds,
        "replicates": replicates,
        "by_seed": by_seed if replicates is None else {},
        "by_replicate": by_seed if replicates is not None else {},
        "by_repo": repo_rates,
        "pass_at_k": None,
        "statistical_note": (
            "Descriptive unseeded replicates; no fixed HTTP seed or paired RNG claim."
            if replicates is not None
            else "Descriptive only. Seeds repeat tasks; not independent tasks. Paired clustered uncertainty required separately."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize complete evaluations under the frozen validation contract."
    )
    parser.add_argument("--per-task", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    units = parser.add_mutually_exclusive_group(required=True)
    units.add_argument("--seeds", type=int, nargs="+")
    units.add_argument("--replicates", type=int, nargs="+")
    parser.add_argument("--diagnostic-repos", nargs="*", default=[])
    parser.add_argument("--health-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.per_task.read_text().splitlines() if line.strip()]
    ids = args.ids.read_text().splitlines()
    health_manifest = json.loads(args.health_manifest.read_text())
    result = summarize(
        rows,
        ids,
        args.seeds or [],
        args.diagnostic_repos,
        health_manifest,
        replicates=args.replicates,
    )
    # Never silently replace previous metrics.
    with args.out.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"n_eval": result["n_eval"], "resolve_rate_all": result["resolve_rate_all"]}))


if __name__ == "__main__":
    main()
