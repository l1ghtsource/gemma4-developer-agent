import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.action_guidance import ActionBinding
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import (
    diagnose_guided_native_task,
    require_guided_diagnostic_settings,
)
from gemma4_agent.trajectories.guided_quality_diagnostics import review_fresh_variant
from gemma4_agent.trajectories.native_preparation import preparation_profile
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost

type ActionGuidanceMethod = Literal[
    "joint", "prospective_action_guidance_v1", "bound_action_guidance_v1", "json_action_guidance_v1"
]
ACTION_GUIDANCE_METHODS: tuple[ActionGuidanceMethod, ...] = (
    "joint",
    "prospective_action_guidance_v1",
)
BOUND_ACTION_GUIDANCE_METHODS: tuple[ActionGuidanceMethod, ...] = (
    "joint",
    "bound_action_guidance_v1",
)
JSON_ACTION_GUIDANCE_METHODS: tuple[ActionGuidanceMethod, ...] = (
    "joint",
    "json_action_guidance_v1",
)


async def diagnose_action_guidance_quality_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    method: ActionGuidanceMethod,
) -> dict[str, Any]:
    """Measure one fresh source method with all quality stages; never admit a record."""
    require_guided_diagnostic_settings(settings)
    if (
        method
        not in {
            *ACTION_GUIDANCE_METHODS,
            *BOUND_ACTION_GUIDANCE_METHODS,
            *JSON_ACTION_GUIDANCE_METHODS,
        }
        or settings.teaching_mode != "reference_solution"
    ):
        raise ValueError(
            "Action guidance comparison supports only its two frozen full-reference methods"
        )
    if output.exists():
        raise ValueError("Action guidance comparison cannot reopen a completed or partial source")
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
        "schema": (
            "quarantined_json_action_guidance_quality_v1"
            if method == "json_action_guidance_v1"
            else "quarantined_bound_action_guidance_quality_v1"
            if method == "bound_action_guidance_v1"
            else "quarantined_prospective_action_guidance_quality_v1"
        ),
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
            raise ValueError("Action guidance quality review changed the original source")
        result["original_source_hashes"] = before
    variant.update(accepted=False, training_qualified=False)
    result["variants"].append(variant)
    write_json(output / "quality-diagnostic.json", result)
    return result


async def run_action_guidance_quality(
    root: Path, output: Path, policies: Path, *, action_binding: ActionBinding = "advisory"
) -> None:
    """Run one frozen source-order comparison; no historical records or full-factory admission."""
    registration = json.loads((output / "registration.json").read_bytes())
    if action_binding not in {"advisory", "current_proposal_v1", "json_proposal_or_read_v1"}:
        raise ValueError("Unknown closed action-guidance comparison")
    bound = action_binding == "current_proposal_v1"
    json_wire = action_binding == "json_proposal_or_read_v1"
    methods = (
        JSON_ACTION_GUIDANCE_METHODS
        if json_wire
        else BOUND_ACTION_GUIDANCE_METHODS
        if bound
        else ACTION_GUIDANCE_METHODS
    )
    scope = (
        "quarantined_json_action_guidance_comparison"
        if json_wire
        else "quarantined_bound_action_guidance_comparison"
        if bound
        else "quarantined_prospective_action_guidance_comparison"
    )
    if (
        registration["scope"] != scope
        or registration["source_methods"] != list(methods)
        or registration["diagnostic_only"] is not True
        or registration["training_export_authorized"] is not False
        or registration["no_later_promotion"] is not True
        or registration["source_completion_limit"] != 8192
        or registration["native_preparation_profile"] != "bounded_native_v1"
        or registration["guide_completion_limit"] != 16384
        or registration["guide_response_tokens"] != 2048
        or registration["guide_call_limit"] != 60
        or (bound and registration.get("actor_action_binding") != "current_proposal_v1")
        or (bound and registration.get("guide_tool_choice") != "required_strict")
        or (bound and registration.get("actor_tool_choice") != "named_strict_bound")
        or (json_wire and registration.get("actor_action_binding") != "json_proposal_or_read_v1")
        or (
            json_wire and registration.get("guide_response_format") != "original_sdk_json_schema_v1"
        )
        or (
            json_wire
            and registration.get("actor_response_format")
            != "current_proposal_or_public_read_json_schema_v1"
        )
        or (json_wire and registration.get("native_reasoning_only") is not True)
        or (json_wire and registration.get("structural_wire_projection_declared") is not True)
    ):
        raise ValueError(
            "Action guidance comparison registration changed its methods or quarantine contract"
        )
    preparation_profile(registration["native_preparation_profile"])
    pins = registration["source_hashes"]
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned action guidance comparison input changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Action guidance parent cohort changed")
    ids = registration["ids"]
    if not ids or len(ids) > 6 or len(set(ids)) != len(ids):
        raise ValueError("Action guidance comparison requires one to six unique frozen IDs")
    if type(registration["workers"]) is not int or not 1 <= registration["workers"] <= 2:
        raise ValueError("Action guidance comparison permits at most two global source workers")
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    if [task["instance_id"] for task in tasks[: len(ids)]] != ids:
        raise ValueError(
            "Action guidance comparison must preserve the first fixed source-order tasks"
        )
    settings = NaturalSettings.model_validate(registration["generation_settings"])
    require_guided_diagnostic_settings(settings)
    if (
        settings.teaching_mode != "reference_solution"
        or settings.minimum_trajectory_reasoning_tokens < 64
    ):
        raise ValueError(
            "Action guidance comparison requires full reference and genuine public thinking"
        )
    semaphore = asyncio.Semaphore(registration["workers"])
    rows: dict[tuple[str, str], dict[str, Any]] = {}

    async def collect(task: dict[str, Any], method: ActionGuidanceMethod) -> None:
        async with semaphore:
            key = task["instance_id"] + "__" + method
            if Path(key).name != key or key in {".", ".."}:
                raise ValueError("Action guidance task identifier is not a closed artifact name")
            directory = output / "artifacts" / key
            try:
                row = await diagnose_action_guidance_quality_task(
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
            raise ValueError("Action guidance input changed during comparison: " + name)
    outcomes = [rows[(iid, method)] for iid in ids for method in methods]
    if list(output.rglob("sft.json")) or any(
        row.get("accepted") is not False or row.get("training_qualified") is not False
        for row in outcomes
    ):
        raise ValueError("Action guidance raw comparison cannot promote or export records")
    write_json(output / "outcomes.json", outcomes)
    write_json(
        output / "summary.json",
        {
            "schema": (
                "quarantined_json_action_guidance_summary_v1"
                if json_wire
                else "quarantined_bound_action_guidance_summary_v1"
                if bound
                else "quarantined_prospective_action_guidance_summary_v1"
            ),
            "complete": len(outcomes) == 2 * len(ids),
            "planned_task_method_outcomes": 2 * len(ids),
            "source_methods": list(methods),
            "actor_completion_limit_both_methods": 8192,
            "candidate_private_guide_completion_limit": 16384,
            "guide_cost_is_additional_factory_cost": True,
            "cost": natural_provider_cost(output),
            "accepted": 0,
            "training_qualified_records": 0,
            "no_sft_export": True,
            "no_later_promotion": True,
            "all_full_qualification_gates_still_required": True,
        },
    )
