import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.causal_retention_stage import select_causal_retention
from gemma4_agent.trajectories.contracts import CollectionConfig, digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import (
    diagnose_guided_native_task,
    require_guided_diagnostic_settings,
)
from gemma4_agent.trajectories.guided_quality_diagnostics import review_fresh_variant
from gemma4_agent.trajectories.native_preparation import (
    NativePreparationProfile,
    preparation_profile,
)
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost

CAUSAL_PROFILES: tuple[Literal["all"], Literal["causal_whole_field_v1"]] = (
    "all",
    "causal_whole_field_v1",
)


async def diagnose_causal_quality_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    *,
    native_preparation: NativePreparationProfile = "bounded_native_v1",
) -> dict[str, Any]:
    """Freeze one causal selection before either quality view; never admit any source or view."""
    require_guided_diagnostic_settings(settings)
    if settings.teaching_mode != "reference_solution" or settings.thought_retention != "all":
        raise ValueError(
            "Causal diagnostics require a fresh full-reference source with all thoughts"
        )
    if output.exists():
        raise ValueError("Causal diagnostics require a new source path")
    raw = await diagnose_guided_native_task(
        root, task, settings, output, policies, native_preparation=native_preparation
    )
    result: dict[str, Any] = {
        "schema": "quarantined_causal_quality_diagnostic_v1",
        "instance_id": task["instance_id"],
        "diagnostic_only": True,
        "accepted": False,
        "training_qualified": False,
        "no_later_promotion": True,
        "no_sft_export": True,
        "private_expert_and_eligibility_unassessed": True,
        "full_qualification_gates_not_waived": True,
        "source": raw,
        "variants": [],
    }
    selected = raw.get("first_complete_budget_native_attempt")
    if selected is None:
        result["variants"] = [
            {
                "profile": name,
                "started": False,
                "accepted": False,
                "training_qualified": False,
                "reason": "No complete budget/native source path",
            }
            for name in CAUSAL_PROFILES
        ]
    else:
        source = output / f"attempt-{selected}"
        original_hashes = {str(p): digest(p) for p in source.rglob("*") if p.is_file()}
        selection = output / "causal-selection"
        selection_error = None
        try:
            config = CollectionConfig.model_validate(
                json.loads((root / "config.json").read_bytes())
            )
            await select_causal_retention(
                config,
                task,
                json.loads((source / "messages.json").read_bytes()),
                selection,
                source_policy=(policies / "natural_rollout.md").read_text(),
                selector_policy=(policies / "causal_thought_retention.md").read_text(),
            )
        except Exception as exc:
            selection_error = f"{type(exc).__name__}: {exc}"
        result["selection_error"] = selection_error
        result["selection_fixed_before_any_projection_review"] = True
        for name in CAUSAL_PROFILES:
            if name == "causal_whole_field_v1" and selection_error is not None:
                variant = {"profile": name, "started": False, "reason": selection_error}
            else:
                try:
                    async with asyncio.timeout(1800):
                        variant = await review_fresh_variant(
                            root,
                            task,
                            settings,
                            output / "variants" / name,
                            policies,
                            source,
                            name,
                            native_preparation,
                            causal_selection=selection if name == "causal_whole_field_v1" else None,
                        )
                except Exception as exc:
                    variant = {
                        "profile": name,
                        "started": True,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            variant.update(profile=name, accepted=False, training_qualified=False)
            result["variants"].append(variant)
        if original_hashes != {str(p): digest(p) for p in source.rglob("*") if p.is_file()}:
            raise ValueError("Causal measurement changed original generated artifacts")
        result["original_source_hashes"] = original_hashes
    write_json(output / "quality-diagnostic.json", result)
    return result


async def run_causal_quality(root: Path, output: Path, policies: Path) -> None:
    """Execute one frozen small comparison; source, selector and review costs are all factory cost."""
    registration = json.loads((output / "registration.json").read_bytes())
    if (
        registration["scope"] != "quarantined_causal_retention_comparison"
        or registration["diagnostic_only"] is not True
        or registration["training_export_authorized"] is not False
        or registration["no_later_promotion"] is not True
        or registration["quality_profiles"] != list(CAUSAL_PROFILES)
    ):
        raise ValueError(
            "Causal diagnostics cannot admit training records or change projection types"
        )
    pins = registration["source_hashes"]
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned causal comparison source changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Causal comparison parent cohort changed")
    ids = registration["ids"]
    if not ids or len(ids) > 6 or len(set(ids)) != len(ids):
        raise ValueError("Causal comparison requires one to six unique frozen IDs")
    if not 1 <= registration["workers"] <= 2:
        raise ValueError("Causal comparison permits at most two task workers")
    settings = NaturalSettings.model_validate(registration["generation_settings"])
    require_guided_diagnostic_settings(settings)
    if settings.teaching_mode != "reference_solution" or settings.thought_retention != "all":
        raise ValueError("Causal comparison requires full reference and original source thinking")
    native_preparation = preparation_profile(registration["native_preparation_profile"])
    tasks = {
        t["instance_id"]: t
        for t in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    if any(iid not in tasks for iid in ids):
        raise ValueError("Causal comparison task is absent from the pinned cohort")
    semaphore = asyncio.Semaphore(registration["workers"])
    rows = {}

    async def collect(iid: str) -> None:
        async with semaphore:
            directory = output / "artifacts" / iid
            try:
                rows[iid] = await diagnose_causal_quality_task(
                    root,
                    tasks[iid],
                    settings,
                    directory,
                    policies,
                    native_preparation=native_preparation,
                )
            except Exception as exc:
                rows[iid] = {
                    "instance_id": iid,
                    "accepted": False,
                    "training_qualified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "outcome-failure.json", rows[iid])
            write_json(output / "status.json", {"planned": len(ids), "completed": len(rows)})

    await asyncio.gather(*(collect(iid) for iid in ids))
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Causal comparison inputs changed during execution: " + name)
    outcomes = [rows[iid] for iid in ids]
    if list(output.rglob("sft.json")) or any(
        r.get("accepted") is not False or r.get("training_qualified") is not False for r in outcomes
    ):
        raise ValueError("Causal diagnostics cannot export or promote training records")
    write_json(output / "outcomes.json", outcomes)
    write_json(
        output / "summary.json",
        {
            "schema": "quarantined_causal_retention_summary_v1",
            "complete": len(outcomes) == len(ids),
            "planned_source_tasks": len(ids),
            "planned_projection_outcomes": 2 * len(ids),
            "shared_source_generation_counted_once": True,
            "selection_precedes_quality_feedback": True,
            "cost": natural_provider_cost(output),
            "accepted": 0,
            "training_qualified_records": 0,
            "no_sft_export": True,
            "no_later_promotion": True,
            "qualification_gates_not_waived": True,
        },
    )
