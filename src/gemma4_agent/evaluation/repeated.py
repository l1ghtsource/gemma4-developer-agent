import random
import statistics
from collections import defaultdict
from typing import Any


def _interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    result = []
    for q in (0.025, 0.975):
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        result.append(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower))
    return result


def summarize_repeated(
    rows: list[dict[str, Any]],
    task_ids: list[str],
    repeats: int = 5,
    *,
    bootstrap_seed: int = 20261104,
    bootstrap_replicates: int = 10000,
) -> dict[str, Any]:
    """Compare complete repeated base/final outcomes with nested cluster uncertainty.

    Both arms share sampled repository/base-commit clusters. Within a cluster each
    arm independently resamples whole replicate indices, retaining task dependence.
    Actor RNG is not paired. Infrastructure outcomes remain in the denominator.
    """
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Require nonempty unique task IDs")
    if repeats < 2 or bootstrap_replicates < 2:
        raise ValueError("Require repeated observations and bootstrap draws")
    arms = ("base", "rft_rl")
    expected = {(arm, iid, r) for arm in arms for iid in task_ids for r in range(repeats)}
    observed: dict[tuple[str, str, int], bool] = {}
    metadata: dict[str, tuple[str, str]] = {}
    for row in rows:
        key = (row["arm"], row["instance_id"], row["replicate"])
        if type(row["replicate"]) is not int or key not in expected or key in observed:
            raise ValueError("Unexpected or duplicate arm/task/replicate")
        if type(row["resolved"]) is not bool:
            raise ValueError("Outcome must be a measured boolean")
        cluster = (row["repo"], row["base_commit"])
        if not all(isinstance(v, str) and v for v in cluster):
            raise ValueError("Require frozen repository and base-commit metadata")
        iid = row["instance_id"]
        if metadata.setdefault(iid, cluster) != cluster:
            raise ValueError("Task metadata changed across arms or replicates")
        observed[key] = row["resolved"]
    if set(observed) != expected:
        raise ValueError("Incomplete repeated comparison")
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for iid in task_ids:
        grouped[metadata[iid]].append(iid)
    clusters = list(grouped.values())
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in arms:
        passes = [sum(observed[(arm, iid, r)] for iid in task_ids) for r in range(repeats)]
        by_arm[arm] = {
            "passes_by_replicate": passes,
            "pass_at_1_by_replicate": [p / len(task_ids) for p in passes],
            "mean_pass_at_1": sum(passes) / (len(task_ids) * repeats),
            "replicate_pass_at_1_sd": statistics.stdev(p / len(task_ids) for p in passes),
        }
    rng = random.Random(bootstrap_seed)
    samples: dict[str, list[float]] = {arm: [] for arm in arms}
    differences = []
    for _ in range(bootstrap_replicates):
        totals = dict.fromkeys(arms, 0)
        denominator = 0
        for cluster in rng.choices(clusters, k=len(clusters)):
            denominator += len(cluster) * repeats
            for arm in arms:
                indices = rng.choices(range(repeats), k=repeats)
                totals[arm] += sum(observed[(arm, iid, r)] for iid in cluster for r in indices)
        for arm in arms:
            samples[arm].append(totals[arm] / denominator)
        differences.append((totals["rft_rl"] - totals["base"]) / denominator)
    for arm in arms:
        by_arm[arm]["interval_95"] = _interval(samples[arm])
    return {
        "n_tasks": len(task_ids),
        "repeats_per_arm": repeats,
        "n_observations": len(rows),
        "repository_base_commit_clusters": len(clusters),
        "arms": by_arm,
        "difference_rft_rl_minus_base": {
            "mean_pass_at_1": by_arm["rft_rl"]["mean_pass_at_1"] - by_arm["base"]["mean_pass_at_1"],
            "interval_95": _interval(differences),
        },
        "bootstrap": {"seed": bootstrap_seed, "replicates": bootstrap_replicates},
        "limitation": "Adaptive TUNE159 development tasks, not blind transfer; repetitions do not create new tasks. Nested repository/base-commit and independent-arm replicate bootstrap is finite-sample approximate; model RNG is not paired. Mean pass@1 is not pass@5.",
    }
