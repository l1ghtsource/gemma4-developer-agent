import argparse
import asyncio
import fcntl
import json
from pathlib import Path

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import (
    diagnose_guided_native_task,
    require_guided_diagnostic_settings,
)
from gemma4_agent.trajectories.native_preparation import preparation_profile
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost


async def run(root: Path, output: Path, policies: Path) -> None:
    registration = json.loads((output / "registration.json").read_text())
    if (
        registration["scope"] != "quarantined_guided_native_diagnostic"
        or registration["diagnostic_only"] is not True
        or registration["training_export_authorized"] is not False
    ):
        raise ValueError("Raw guided diagnostics cannot authorize a training export")
    for name, expected in registration["source_hashes"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned guided diagnostic source changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Pinned diagnostic parent cohort changed")
    settings = NaturalSettings.model_validate(registration["settings"])
    require_guided_diagnostic_settings(settings)
    native_preparation = preparation_profile(
        registration.get("native_preparation_profile", "legacy")
    )
    ids = registration["ids"]
    if not ids or len(ids) > 12 or len(set(ids)) != len(ids):
        raise ValueError("Raw guided diagnostic requires one to twelve unique frozen IDs")
    if not 1 <= registration["workers"] <= 2:
        raise ValueError("Each guided diagnostic arm permits at most two workers")
    tasks = {
        task["instance_id"]: task
        for task in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    if any(iid not in tasks for iid in ids):
        raise ValueError("Guided diagnostic ID is absent from the frozen parent cohort")
    semaphore = asyncio.Semaphore(registration["workers"])
    results = {}

    async def collect(iid: str) -> None:
        async with semaphore:
            results[iid] = await diagnose_guided_native_task(
                root,
                tasks[iid],
                settings,
                output / "artifacts" / iid,
                policies,
                native_preparation=native_preparation,
            )
            write_json(
                output / "status.json",
                {"planned": len(ids), "completed": len(results), "diagnostic_only": True},
            )

    await asyncio.gather(*(collect(iid) for iid in ids))
    rows = [results[iid] for iid in ids]
    for name, expected in registration["source_hashes"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned guided diagnostic input changed during execution: " + name)
    write_json(output / "outcomes.json", rows)
    write_json(
        output / "summary.json",
        {
            "schema": "quarantined_guided_native_summary_v1",
            "complete": len(rows) == len(ids),
            "planned": len(ids),
            "teaching_mode": settings.teaching_mode,
            "native_preparation_profile": native_preparation,
            "complete_budget_native": sum(row["complete_budget_native"] for row in rows),
            "complete_budget_native_first_attempt": sum(
                row.get("first_complete_budget_native_attempt") == 0 for row in rows
            ),
            "tasks_with_native_check": sum(
                any(attempt.get("native_checked") for attempt in row["attempts"]) for row in rows
            ),
            "native_positive_any_patch_including_partial": sum(
                any(attempt.get("native_passed") for attempt in row["attempts"]) for row in rows
            ),
            "native_on_partial_or_invalid_trace": sum(
                row["native_on_partial_or_invalid_trace"] for row in rows
            ),
            "attempts": sum(len(row["attempts"]) for row in rows),
            "cost": natural_provider_cost(output),
            "diagnostic_only": True,
            "training_qualified_records": 0,
            "replay_or_factual_quality_qualified": False,
            "private_expert_or_critic_calls": 0,
            "no_sft_export": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure quarantined guided teacher generation; never export training data"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "status.json").exists() or (args.output / "artifacts").exists():
            raise ValueError("Never duplicate a frozen guided diagnostic")
        asyncio.run(run(args.root, args.output, args.policies))


if __name__ == "__main__":
    main()
