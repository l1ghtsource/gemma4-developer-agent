import asyncio
import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import (
    diagnose_guided_native_task,
    require_guided_diagnostic_settings,
)
from gemma4_agent.trajectories.guided_quality_diagnostics import review_fresh_variant
from gemma4_agent.trajectories.native_preparation import (
    NativePreparationProfile,
    preparation_profile,
)
from gemma4_agent.trajectories.natural import NaturalSettings, require_completion_profile
from gemma4_agent.trajectories.natural_report import natural_provider_cost
from gemma4_agent.trajectories.pipeline import validate_inputs
from gemma4_agent.trajectories.sandbox import SnapshotExtractionProfile, snapshot_extraction_source
from gemma4_agent.trajectories.teacher_endpoint import inspect_teacher_endpoint


async def diagnose_blind_teacher_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    *,
    native_preparation: NativePreparationProfile = "bounded_native_v1",
    native_extraction: SnapshotExtractionProfile = "data_v1",
) -> dict[str, Any]:
    """Keep original native reasoning, then separately test the fresh retained path."""
    require_guided_diagnostic_settings(settings, blind_native=True)
    if settings.minimum_trajectory_reasoning_tokens < 64:
        raise ValueError("Blind teacher requires the genuine native thinking quota")
    source_method = (
        "budgeted_blind_native_v1"
        if settings.completion_control == "budgeted_blind_v1"
        else "blind_native_v1"
    )
    source = await diagnose_guided_native_task(
        root,
        task,
        settings,
        output,
        policies,
        source_method=source_method,
        source_completion_limit=8192,
        native_preparation=native_preparation,
        **({"native_extraction": native_extraction} if native_extraction != "data_v1" else {}),
    )
    result: dict[str, Any] = {
        "schema": "quarantined_blind_native_teacher_quality_v1",
        "instance_id": task["instance_id"],
        "source": source,
        "source_method": source_method,
        "completion_control": settings.completion_control,
        "reference_visible": False,
        "reasoning_source": "original_provider_native_fields",
        "native_preparation_profile": native_preparation,
        "native_extraction_profile": native_extraction,
        "posthoc_reasoning": False,
        "accepted": False,
        "training_qualified": False,
        "no_sft_export": True,
        "no_later_promotion": True,
        "full_qualification_gates_not_waived": True,
    }
    selected = source.get("first_complete_budget_native_attempt")
    variant: dict[str, Any] = {"started": False, "reason": "No complete budget/native source path"}
    if selected is not None:
        directory = output / f"attempt-{selected}"
        before = {str(p): digest(p) for p in directory.rglob("*") if p.is_file()}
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
                    native_preparation,
                    **(
                        {"native_extraction": native_extraction}
                        if native_extraction != "data_v1"
                        else {}
                    ),
                )
        except Exception as exc:
            variant = {"started": True, "error": f"{type(exc).__name__}: {exc}"}
        if before != {str(p): digest(p) for p in directory.rglob("*") if p.is_file()}:
            raise ValueError("Quality review changed original DeepSeek source artifacts")
        result["original_source_hashes"] = before
    variant.update(accepted=False, training_qualified=False)
    result["variants"] = [variant]
    write_json(output / "quality-diagnostic.json", result)
    return result


async def run_blind_teacher_quality(root: Path, output: Path, policies: Path) -> None:
    """Enter one bounded registration once; never resume a partial or completed run."""
    if (output / "status.json").exists() or (output / "artifacts").exists():
        raise ValueError("Blind native teacher pilot cannot resume an existing run")
    registration = json.loads((output / "registration.json").read_text())
    settings = NaturalSettings.model_validate(registration["generation_settings"])
    budgeted = settings.completion_control == "budgeted_blind_v1"
    source_method = "budgeted_blind_native_v1" if budgeted else "blind_native_v1"
    scope = (
        "quarantined_budgeted_blind_teacher_pilot_v1"
        if budgeted
        else "quarantined_blind_native_teacher_pilot_v1"
    )
    if (
        registration["scope"] != scope
        or registration["source_method"] != source_method
        or registration["source_completion_limit"] != 8192
        or registration["training_export_authorized"] is not False
        or registration["no_later_promotion"] is not True
    ):
        raise ValueError("Blind native pilot scope or original limits changed")
    pins = registration["source_hashes"]
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Frozen blind teacher input changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Blind teacher parent cohort changed")
    config, _ = validate_inputs(root)
    require_completion_profile(config, settings, 8192)
    if config.teacher_protocol not in {"deepseek_api", "deepseek_relay", "deepseek_vllm"}:
        raise ValueError("Blind teacher pilot requires the new explicit DeepSeek protocol")
    if not config.teacher_tokenizer or not 1 <= registration["workers"] <= 2:
        raise ValueError("Blind teacher requires a local tokenizer and one or two workers")
    ids = registration["ids"]
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    if (
        not 1 <= len(ids) <= 6
        or len(set(ids)) != len(ids)
        or [t["instance_id"] for t in tasks[: len(ids)]] != ids
    ):
        raise ValueError("Blind teacher requires the first one to six frozen source-order tasks")
    require_guided_diagnostic_settings(settings, blind_native=True)
    native_preparation = preparation_profile(
        registration.get("native_preparation_profile", "bounded_native_v1")
    )
    if native_preparation == "legacy":
        raise ValueError("Blind teacher requires bounded native preparation")
    native_extraction: SnapshotExtractionProfile = registration.get(
        "native_extraction_profile", "data_v1"
    )
    snapshot_extraction_source(native_extraction)
    discovery = await inspect_teacher_endpoint(config)
    write_json(output / "actual-endpoint-discovery.json", discovery)
    if not discovery["passed"]:
        raise ValueError("Actual DeepSeek route is unavailable; no model call was made")
    semaphore = asyncio.Semaphore(registration["workers"])
    rows = {}

    async def collect(task: dict[str, Any]) -> None:
        iid = task["instance_id"]
        if not isinstance(iid, str) or Path(iid).name != iid or iid in {".", ".."}:
            raise ValueError("Task identifier is not a closed artifact name")
        async with semaphore:
            directory = output / "artifacts" / (iid + "__" + source_method)
            try:
                row = await diagnose_blind_teacher_task(
                    root,
                    task,
                    settings,
                    directory,
                    policies,
                    native_preparation=native_preparation,
                    native_extraction=native_extraction,
                )
            except Exception as exc:
                row = {
                    "instance_id": iid,
                    "accepted": False,
                    "training_qualified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "outcome-failure.json", row)
            rows[iid] = row
            write_json(output / "status.json", {"planned": len(ids), "completed": len(rows)})

    await asyncio.gather(*(collect(t) for t in tasks[: len(ids)]))
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Blind teacher input changed during collection: " + name)
    if list(output.rglob("sft.json")):
        raise ValueError("Raw blind teacher pilot must not export SFT records")
    outcomes = [rows[iid] for iid in ids]
    write_json(output / "outcomes.json", outcomes)
    write_json(
        output / "summary.json",
        {
            "planned": len(ids),
            "completed": len(outcomes),
            "cost": natural_provider_cost(output),
            "accepted": 0,
            "training_qualified": 0,
            "no_sft_export": True,
            "manual_semantic_inspection_completed": False,
            "student_benefit_measured": False,
        },
    )
