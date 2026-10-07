import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts import ROOT
from scripts.runtime.research_state import tree_digest, tree_hashes, verify_snapshot, write_json
from scripts.runtime.runtime_tools import sha256


def frozen_selection_ids(root: Path = ROOT) -> list[str]:
    split = root / "experiments/_splits/cv_v1"
    manifest = json.loads((split / "manifest.json").read_text())
    if sha256(root / "data/tasks.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Frozen task dataset changed")
    pools: dict[str, list[str]] = {}
    seen: set[str] = set()
    for name in ("dev", "selection", "final_holdout"):
        path = split / f"{name}_ids.txt"
        ids = path.read_text().splitlines()
        if sha256(path) != manifest["files_sha256"][path.name]:
            raise ValueError(f"Frozen IDs changed: {name}")
        if len(ids) != manifest["counts"][name]["n"] or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid frozen pool: {name}")
        if seen.intersection(ids):
            raise ValueError("Frozen pools overlap")
        seen.update(ids)
        pools[name] = ids
    return pools["selection"]


def selection_health(root: Path, binding: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    recovery = json.loads((root / binding["evidence_recovery"]).read_text())
    source = (root / recovery["closed_evaluator_source"]).resolve()
    if not source.is_relative_to((root / ".runtime/closed-health").resolve()):
        raise ValueError("Held-out health must remain in closed storage")
    if sha256(source) != recovery["closed_source_sha256"]:
        raise ValueError("Closed health evidence changed")
    original = json.loads(source.read_text())
    if original.get("split_id") != "cv_v1" or original.get("eval_protocol") != "gold_all":
        raise ValueError("Selection health requires the retained all-task environment audit")
    tasks = {
        iid: {key: original["tasks"][iid][key] for key in ("repo", "env_healthy")} for iid in ids
    }
    if any(not isinstance(task["env_healthy"], bool) for task in tasks.values()):
        raise ValueError("Missing frozen health flag")
    return {
        "schema_version": "selection_health_v1",
        "split_id": "cv_v1",
        "eval_protocol": "selection",
        "source_sha256": sha256(source),
        "tasks": tasks,
    }


def execution_run(public: Path, root: Path = ROOT) -> Path:
    public_plan = verify_snapshot(public)
    if public_plan["eval_protocol"] != "selection":
        return public
    run = root / ".runtime/closed-selection" / public.name
    if sha256(run / "run.json") != public_plan["closed_execution_registration_sha256"]:
        raise ValueError("Closed execution registration changed")
    private_plan = verify_snapshot(run)
    if (
        private_plan["eval_protocol"] != "selection"
        or private_plan["exp_id"] != public.name
        or private_plan["candidate_sha256"] != public_plan["candidate_sha256"]
        or private_plan["output_visibility"] != "aggregate_only"
    ):
        raise ValueError("Selection execution binding mismatch")
    return run


def publish_status(run: Path, root: Path = ROOT) -> None:
    public = root / "experiments" / run.name
    if execution_run(public, root) != run:
        raise ValueError("Only closed selection execution can publish aggregate metrics")
    status = json.loads((run / "metrics.json").read_text())
    keys = (
        "schema_version",
        "exp_id",
        "status",
        "incomplete",
        "decision",
        "started_at_utc",
        "finished_at_utc",
        "stage1_replay",
        "paired_comparison",
        "progress",
        "pid",
        "decision_reason",
    )
    aggregate = {key: status[key] for key in keys if key in status}
    if "progress" in aggregate:
        aggregate["progress"] = {
            key: value
            for key, value in aggregate["progress"].items()
            if key in {"completed", "planned", "observed_passes", "partial"}
        }
    derived = status.get("derived")
    if derived is not None:
        allowed = {
            "n_tasks",
            "n_eval",
            "n_solved",
            "resolve_rate_all",
            "n_env_healthy",
            "n_health_mask_excluded",
            "n_env_error",
            "resolve_rate_healthy",
            "resolve_rate_macro_repos",
            "diagnostic_only_repos",
            "resolve_rate_macro_repos_min5",
            "outcome_counts",
            "mean_agent_wall_s",
            "median_agent_wall_s",
            "p90_agent_wall_s",
            "p95_agent_wall_s",
            "max_agent_wall_s",
            "mean_tool_calls",
            "seeds",
            "replicates",
            "by_seed",
            "by_replicate",
            "by_repo",
            "pass_at_k",
            "statistical_note",
        }
        aggregate["derived"] = {key: value for key, value in derived.items() if key in allowed}
    else:
        aggregate["derived"] = None
    if status.get("error"):
        aggregate["error"] = "Execution stopped; technical details remain in closed storage"
    write_json(public / "metrics.json", aggregate)


def register_selection(parent: Path) -> Path:
    from gemma4_agent.evaluation import runner

    root = runner.ROOT
    if not parent.resolve().is_relative_to((root / "experiments").resolve()):
        raise ValueError("Selection parent must be a registered project experiment")
    parent_plan = verify_snapshot(parent)
    parent_metrics = json.loads((parent / "metrics.json").read_text())
    if (
        parent_plan["eval_protocol"] != "dev"
        or parent_metrics["status"] != "done"
        or parent_metrics["incomplete"]
        or parent_metrics["derived"]["n_eval"] != parent_plan["planned_observations"]
    ):
        raise ValueError("Selection baseline requires a complete registered dev parent")
    if parent_plan["harness"]["adapters_registered"]:
        raise ValueError("This selection baseline requires the no-LoRA parent")
    binding, gpu = runner.preflight()
    if binding != parent_plan["harness"]["local_environment_binding"]:
        raise ValueError("Selection environment differs from the dev baseline")
    ids = frozen_selection_ids(root)
    health = selection_health(root, binding, ids)
    indices = [
        int(match[1])
        for path in (root / "experiments").iterdir()
        if (match := re.fullmatch(r"\d{4}-\d{2}-\d{2}_(\d{3})_[a-z0-9-]+", path.name))
    ]
    name = f"{datetime.now(UTC):%Y-%m-%d}_{max(indices, default=0) + 1:03d}_no-lora-selection"
    public = root / "experiments" / name
    run = root / ".runtime/closed-selection" / name
    run.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    run.mkdir(mode=0o700)
    runner.populate(
        run,
        ids,
        binding,
        gpu,
        diagnostic=False,
        evidence=None,
        submission_source=parent / "config/submission",
        candidate_label=parent_plan["candidate_label"],
    )
    plan = json.loads((run / "run.json").read_text())
    if plan["candidate_sha256"] != parent_plan["candidate_sha256"]:
        raise ValueError("Selection candidate differs from its parent")
    for key in ("model_revision", "hardware"):
        if plan[key] != parent_plan[key]:
            raise ValueError(f"Selection execution changed: {key}")
    for key, value in parent_plan["harness"].items():
        if key in plan["harness"] and plan["harness"][key] != value:
            raise ValueError(f"Selection harness changed: {key}")
    if (
        plan["effective_config"]["requested_sampling"]
        != parent_plan["effective_config"]["requested_sampling"]
    ):
        raise ValueError("Selection sampling changed")
    if (
        plan["effective_config"]["events_compaction"]
        != parent_plan["effective_config"]["events_compaction"]
    ):
        raise ValueError("Selection compaction changed")
    write_json(run / "config/health_manifest.json", health)
    shutil.copyfile(parent / "run.json", run / "config/parent_run.json")
    shutil.copyfile(parent / "metrics.json", run / "config/parent_metrics.json")
    if (parent / "config/candidate_source.json").is_file():
        shutil.copyfile(
            parent / "config/candidate_source.json", run / "config/candidate_source.json"
        )
    plan.update(
        parent_exp=parent.name,
        eval_protocol="selection",
        output_visibility="aggregate_only",
        hypothesis="Measure the unchanged no-LoRA baseline on the frozen selection pool",
        single_change="Evaluation pool changes from dev75 to selection27; solver configuration is unchanged",
        health_manifest_sha256=sha256(run / "config/health_manifest.json"),
        effective_config=parent_plan["effective_config"],
        selection_rule="Establish aggregate-only reference after all selection observations; no candidate ranking or task-level tuning",
        feedback_budget={"candidate_count": 1, "replicates": 1, "planned_observations": len(ids)},
        parent_registration_sha256=sha256(parent / "run.json"),
        parent_candidate_sha256=tree_digest(parent / "config/submission"),
        closed_storage=str(run.relative_to(root)),
        wrapper_change="Selection registration and closed output publication; solver execution policy unchanged",
    )
    plan["input_hashes"] = {"config/" + k: v for k, v in tree_hashes(run / "config").items()}
    plan["input_hashes"].update({"splits/" + k: v for k, v in tree_hashes(run / "splits").items()})
    write_json(run / "run.json", plan)
    public.mkdir()
    shutil.copytree(
        run / "config", public / "config", ignore=shutil.ignore_patterns("health_manifest.json")
    )
    shutil.copytree(run / "splits", public / "splits")
    public_plan = dict(plan)
    public_plan["closed_input_hashes"] = plan["input_hashes"]
    public_plan["input_hashes"] = {
        "config/" + k: v for k, v in tree_hashes(public / "config").items()
    }
    public_plan["input_hashes"].update(
        {"splits/" + k: v for k, v in tree_hashes(public / "splits").items()}
    )
    public_plan["closed_execution_registration_sha256"] = sha256(run / "run.json")
    write_json(public / "run.json", public_plan, exclusive=True)
    publish_status(run, root)
    (public / "experiment.md").write_text(
        f"# {name} — no-LoRA selection baseline\n\n"
        f"Parent: [{parent.name}](../{parent.name}/experiment.md). Protocol: cv_v1 selection.\n\n"
        "## Registered before run\n\n"
        "Measure the unchanged Andrey-derived no-LoRA candidate on all 27 frozen selection tasks. "
        "One unseeded replicate; no RNG pairing or improvement claim. Prompt, tools, sampling, "
        "budgets, model, Docker image and scoring policy match the dev baseline. "
        "The wrapper adds closed output handling.\n\n"
        "Registration and frozen hashes: [run.json](run.json). "
        "Aggregate lifecycle/results: [metrics.json](metrics.json). "
        "All planned tasks remain in the primary denominator; the pre-run health mask "
        "provides a secondary aggregate diagnostic.\n\n"
        "## Feedback and decision\n\n"
        "Budget: one candidate, 27 observations. Per-task rows, agent messages, patches, "
        "verifier labels, health flags and detailed logs remain in ignored node-local "
        "`.runtime/closed-selection/`. Only aggregate feedback is published. Final27 is excluded. "
        "Stop on input, serving or sampling drift. Decision remains pending until the complete batch.\n"
    )
    index = root / "experiments/README.md"
    separator = "|---|---|---:|---|---|\n"
    row = f"| [{name}]({name}/experiment.md) | cv_v1 selection, aggregate only | 27 planned | [Status / progress]({name}/metrics.json) | pending |\n"
    index.write_text(index.read_text().replace(separator, separator + row, 1))
    return public
