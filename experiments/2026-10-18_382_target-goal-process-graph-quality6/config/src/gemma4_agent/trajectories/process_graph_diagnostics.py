import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import (
    diagnose_guided_native_task,
    require_guided_diagnostic_settings,
)
from gemma4_agent.trajectories.guided_quality_diagnostics import review_fresh_variant
from gemma4_agent.trajectories.native_preparation import preparation_profile
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost

type ProcessGraphMethod = Literal["joint", "process_graph_realization_v3"]
PROCESS_GRAPH_METHODS: tuple[ProcessGraphMethod, ...] = (
    "joint",
    "process_graph_realization_v3",
)


async def diagnose_process_graph_quality_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    method: ProcessGraphMethod,
) -> dict[str, Any]:
    """Measure one fresh source method with all quality stages; never admit a record."""
    require_guided_diagnostic_settings(settings)
    if method not in PROCESS_GRAPH_METHODS or settings.teaching_mode != "reference_solution":
        raise ValueError(
            "Process graph comparison supports only its joint/reference and private-graph/native-actor methods"
        )
    if output.exists():
        raise ValueError("Process graph comparison cannot reopen a completed or partial source")
    source = await diagnose_guided_native_task(
        root,
        task,
        settings,
        output,
        policies,
        native_preparation="bounded_native_v1",
        source_method=method,
        source_completion_limit=8192,
    )
    result: dict[str, Any] = {
        "schema": "quarantined_process_graph_quality_v1",
        "instance_id": task["instance_id"],
        "source_method": method,
        "source": source,
        "diagnostic_only": True,
        "accepted": False,
        "training_qualified": False,
        "no_sft_export": True,
        "no_later_promotion": True,
        "private_expert_and_eligibility_unassessed": True,
        "full_qualification_gates_not_waived": True,
        "variants": [],
    }
    selected = source.get("first_complete_budget_native_attempt")
    if selected is None:
        variant = {
            "profile": "all",
            "started": False,
            "reason": "No complete budget/native source path",
        }
    else:
        directory = output / f"attempt-{selected}"
        before = {str(path): digest(path) for path in directory.rglob("*") if path.is_file()}
        try:
            async with asyncio.timeout(1800):
                variant = await review_fresh_variant(
                    root,
                    task,
                    settings,
                    output / "variants/all",
                    policies,
                    directory,
                    "all",
                    "bounded_native_v1",
                )
        except Exception as exc:
            variant = {"profile": "all", "started": True, "error": f"{type(exc).__name__}: {exc}"}
        if before != {str(path): digest(path) for path in directory.rglob("*") if path.is_file()}:
            raise ValueError("Process graph quality review changed the original source")
        result["original_source_hashes"] = before
    variant.update(accepted=False, training_qualified=False)
    result["variants"].append(variant)
    write_json(output / "quality-diagnostic.json", result)
    return result


async def run_process_graph_quality(root: Path, output: Path, policies: Path) -> None:
    """Run one frozen source-order comparison; no historical records or full-factory admission."""
    if (output / "artifacts").exists() or (output / "status.json").exists():
        raise ValueError("Process graph comparison cannot reopen or resume an existing run")
    registration = json.loads((output / "registration.json").read_bytes())
    if (
        registration["scope"] != "quarantined_process_graph_comparison"
        or registration["source_methods"] != list(PROCESS_GRAPH_METHODS)
        or registration["diagnostic_only"] is not True
        or registration["training_export_authorized"] is not False
        or registration["no_later_promotion"] is not True
        or registration["source_completion_limit"] != 8192
        or registration["native_preparation_profile"] != "bounded_native_v1"
        or registration["window_actions"] != 4
        or registration["maximum_windows"] != 15
        or registration["maximum_branches_per_window"] != 2
        or registration["actor_factory_completion_limit"] != 24576
        or registration["private_factory_completion_limit"] != 32768
        or registration["final_completion_reserve"] != 256
        or registration["actor_full_reference_visible"] is not False
        or registration["temporary_goal_privilege_declared"] is not True
        or registration["whole_window_commit"] is not True
        or registration["replay_mismatch_rejects_branch"] is not True
        or registration["guided_goal_scope"] != "every_nonfinal_guided_window_request"
        or registration["assessment_target_binding"] != "exact_original_assistant_and_index_v1"
    ):
        raise ValueError(
            "Process graph comparison registration changed its methods or quarantine contract"
        )
    methods = PROCESS_GRAPH_METHODS
    preparation_profile(registration["native_preparation_profile"])
    pins = registration["source_hashes"]
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned graph comparison input changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Process graph parent cohort changed")
    ids = registration["ids"]
    if not ids or len(ids) > 6 or len(set(ids)) != len(ids):
        raise ValueError("Process graph comparison requires one to six unique frozen IDs")
    if type(registration["workers"]) is not int or not 1 <= registration["workers"] <= 2:
        raise ValueError("Process graph comparison permits at most two global source workers")
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    if [task["instance_id"] for task in tasks[: len(ids)]] != ids:
        raise ValueError(
            "Process graph comparison must preserve the first fixed source-order tasks"
        )
    settings = NaturalSettings.model_validate(registration["generation_settings"])
    require_guided_diagnostic_settings(settings)
    if (
        settings.teaching_mode != "reference_solution"
        or settings.minimum_trajectory_reasoning_tokens < 64
    ):
        raise ValueError(
            "Process graph comparison requires full reference and genuine public thinking"
        )
    semaphore = asyncio.Semaphore(registration["workers"])
    rows: dict[tuple[str, str], dict[str, Any]] = {}

    async def collect(task: dict[str, Any], method: ProcessGraphMethod) -> None:
        async with semaphore:
            key = task["instance_id"] + "__" + method
            if Path(key).name != key or key in {".", ".."}:
                raise ValueError("Process graph task identifier is not a closed artifact name")
            directory = output / "artifacts" / key
            try:
                row = await diagnose_process_graph_quality_task(
                    root, task, settings, directory, policies, method
                )
            except Exception as exc:
                row = {
                    "instance_id": task["instance_id"],
                    "source_method": method,
                    "accepted": False,
                    "training_qualified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "outcome-failure.json", row)
            rows[(task["instance_id"], method)] = row
            write_json(output / "status.json", {"planned": 2 * len(ids), "completed": len(rows)})

    await asyncio.gather(
        *(collect(task, method) for task in tasks[: len(ids)] for method in methods)
    )
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Process graph input changed during comparison: " + name)
    outcomes = [rows[(iid, method)] for iid in ids for method in methods]
    if list(output.rglob("sft.json")) or any(
        row.get("accepted") is not False or row.get("training_qualified") is not False
        for row in outcomes
    ):
        raise ValueError("Process graph raw comparison cannot promote or export records")
    write_json(output / "outcomes.json", outcomes)
    write_json(
        output / "summary.json",
        {
            "schema": "quarantined_process_graph_summary_v1",
            "complete": len(outcomes) == 2 * len(ids),
            "planned_task_method_outcomes": 2 * len(ids),
            "source_methods": list(methods),
            "selected_source_completion_limit_both_methods": 8192,
            "graph_all_actor_factory_completion_limit": 24576,
            "graph_private_factory_completion_limit": 32768,
            "equal_compute_comparison": False,
            "cost": natural_provider_cost(output),
            "accepted": 0,
            "training_qualified_records": 0,
            "no_sft_export": True,
            "no_later_promotion": True,
            "all_full_qualification_gates_still_required": True,
        },
    )
