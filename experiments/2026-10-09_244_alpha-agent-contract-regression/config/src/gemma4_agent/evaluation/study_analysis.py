import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.runtime.research_state import tree_digest


def completed_rows(run: Path) -> tuple[dict[str, Any], list[str], dict[str, dict[str, Any]]]:
    """Read all declared observations, rejecting partial runs and mutated solvers."""
    plan = json.loads((run / "run.json").read_text())
    status = json.loads((run / "metrics.json").read_text())
    if status["status"] != "done" or status["incomplete"]:
        raise ValueError("Study comparison requires complete runs")
    if tree_digest(run / "config/submission") != plan["candidate_sha256"]:
        raise ValueError("Compared solver package changed")
    ids = (run / "splits/eval_ids.txt").read_text().splitlines()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Study task IDs must be nonempty and unique")
    observations = [json.loads(line) for line in (run / "per_task.jsonl").read_text().splitlines()]
    rows = {r["instance_id"]: r for r in observations}
    if len(rows) != len(observations) or set(rows) != set(ids):
        raise ValueError("Missing, duplicate or unplanned study observations")
    return plan, ids, rows


def paired_results(
    candidate: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    *,
    bootstrap_seed: int = 548,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    """Pair task IDs; unseeded model draws remain independent rollout variation."""
    if set(candidate) != set(control):
        raise ValueError("Paired comparisons require the exact same task IDs")
    if not candidate or bootstrap_replicates < 2:
        raise ValueError("Pairing requires observations and at least two bootstrap replicates")
    gained = sorted(i for i in candidate if candidate[i]["resolved"] and not control[i]["resolved"])
    lost = sorted(i for i in candidate if control[i]["resolved"] and not candidate[i]["resolved"])
    repos: dict[str, list[str]] = defaultdict(list)
    for iid, row in candidate.items():
        if row["repo"] != control[iid]["repo"]:
            raise ValueError("Paired repository mismatch")
        repos[row["repo"]].append(iid)
    units = list(repos.values())
    rng = random.Random(bootstrap_seed)
    differences = []
    for _ in range(bootstrap_replicates):
        sampled = [iid for unit in rng.choices(units, k=len(units)) for iid in unit]
        differences.append(
            sum(int(candidate[i]["resolved"]) - int(control[i]["resolved"]) for i in sampled)
            / len(sampled)
        )
    differences.sort()
    return {
        "n": len(candidate),
        "gained": gained,
        "lost": lost,
        "net_passes": len(gained) - len(lost),
        "task_rate_difference": (len(gained) - len(lost)) / len(candidate),
        "repo_macro_difference": statistics.mean(
            statistics.mean(
                int(candidate[i]["resolved"]) - int(control[i]["resolved"]) for i in unit
            )
            for unit in units
        ),
        "repository_cluster_bootstrap": {
            "seed": bootstrap_seed,
            "replicates": bootstrap_replicates,
            "interval_95": [
                differences[int(0.025 * bootstrap_replicates)],
                differences[min(bootstrap_replicates - 1, int(0.975 * bootstrap_replicates))],
            ],
            "limitation": "Conditional on these adaptive development tasks; repository clusters do not ensure fork-family independence or correct for candidate search. Model RNG is not paired.",
        },
    }


def summarize_study(runs: list[Path], *, common_control: str | None = None) -> dict[str, Any]:
    """Compare all declared candidates to their contemporaneous matched-budget controls."""
    loaded = {run.name: completed_rows(run) for run in runs}
    if not loaded:
        raise ValueError("Study has no runs")
    if len(loaded) != len(runs):
        raise ValueError("Study experiment names must be unique")
    first_plan, first_ids, _ = next(iter(loaded.values()))
    for plan, ids, _ in loaded.values():
        if ids != first_ids or plan["dataset_sha256"] != first_plan["dataset_sha256"]:
            raise ValueError("Study IDs/order or dataset differs")
        if plan.get("evaluation_sdk_sha256") != first_plan.get("evaluation_sdk_sha256"):
            raise ValueError("Study evaluation SDK differs")
        if plan.get("harness") != first_plan.get("harness"):
            raise ValueError("Study harness versions differ")
        for key in (
            "max_model_len",
            "max_time_minutes",
            "max_tool_calls",
            "max_turns",
            "command_timeout_seconds",
        ):
            if plan["effective_config"][key] != first_plan["effective_config"][key]:
                raise ValueError("Study budget or context differs")
        if plan["effective_config"].get("skill_executor_clock") != first_plan[
            "effective_config"
        ].get("skill_executor_clock"):
            raise ValueError("Study skill-executor pacing differs")
    controls = {}
    if common_control is not None:
        if common_control not in loaded:
            raise ValueError("Common control must be a completed experiment in this study")
        controls = {plan["method"]: common_control for plan, _, _ in loaded.values()}
    else:
        for name, (plan, _, _) in loaded.items():
            if plan["variant"] in {"control240", "control360"}:
                if plan["method"] in controls:
                    raise ValueError("A method has multiple matched controls")
                controls[plan["method"]] = name
        if any(plan["method"] not in controls for plan, _, _ in loaded.values()):
            raise ValueError(
                "A method has no matched control; declare a common control if intended"
            )
    comparisons = []
    for name, (plan, ids, rows) in loaded.items():
        control_name = controls[plan["method"]]
        row_values = list(rows.values())
        per_repo: dict[str, list[int]] = defaultdict(list)
        for row in row_values:
            per_repo[row["repo"]].append(int(row["resolved"]))
        comparisons.append(
            {
                "experiment": name,
                "method": plan["method"],
                "variant": plan["variant"],
                "n": len(ids),
                "passes": sum(row["resolved"] for row in row_values),
                "repo_macro": statistics.mean(statistics.mean(v) for v in per_repo.values()),
                "outcomes": dict(Counter(row["outcome"] for row in row_values)),
                "complete_cost": all(row["l4_clock_complete"] for row in row_values),
                "mean_phase1_l4_s": statistics.mean(
                    row["phase1_l4_virtual_s"] for row in row_values
                ),
                "test_patch_conflicts": sum(
                    "Failed to apply test_patch" in (row.get("error") or "") for row in row_values
                ),
                "context_errors": sum(
                    "ContextWindowExceeded" in (row.get("error") or "") for row in row_values
                ),
                "control": control_name,
                "paired": paired_results(rows, loaded[control_name][2]),
            }
        )
    return {
        "schema": "matched_development_study_v1",
        "task_ids": first_ids,
        "purpose": first_plan["development_cohort"]["purpose"],
        "common_control": common_control,
        "comparisons": comparisons,
        "limitation": "Selected regression cohorts are diagnostic evidence, not external317 scores. Full external317 is still adaptive development. Fitted L4 cost never certifies production runtime. All failures and timeouts retain their original outcomes.",
    }
