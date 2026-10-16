import argparse
import asyncio
import fcntl
import json
from pathlib import Path

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_quality_diagnostics import (
    QUALITY_PROFILES,
    diagnose_guided_quality_task,
)
from gemma4_agent.trajectories.native_preparation import preparation_profile
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost


async def run(root: Path, output: Path, policies: Path) -> None:
    registration = json.loads((output / "registration.json").read_text())
    if (
        registration["scope"] != "quarantined_guided_quality_comparison"
        or registration["diagnostic_only"] is not True
        or registration["training_export_authorized"] is not False
        or registration["no_later_promotion"] is not True
        or registration["quality_profiles"] != list(QUALITY_PROFILES)
    ):
        raise ValueError("Guided quality diagnostics cannot authorize training admission")
    for name, expected in registration["source_hashes"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned guided quality source changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Guided quality parent cohort changed")
    ids = registration["ids"]
    if not ids or len(ids) > 6 or len(set(ids)) != len(ids):
        raise ValueError("Guided quality comparison requires one to six frozen task IDs")
    if not 1 <= registration["workers"] <= 2:
        raise ValueError("Guided quality comparison permits at most two task workers")
    settings = NaturalSettings.model_validate(registration["generation_settings"])
    native_preparation = preparation_profile(registration["native_preparation_profile"])
    tasks = {
        value["instance_id"]: value
        for value in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    if any(iid not in tasks for iid in ids):
        raise ValueError("Guided quality task is absent from the pinned cohort")
    semaphore = asyncio.Semaphore(registration["workers"])
    rows = {}

    async def collect(iid: str) -> None:
        async with semaphore:
            try:
                rows[iid] = await diagnose_guided_quality_task(
                    root,
                    tasks[iid],
                    settings,
                    output / "artifacts" / iid,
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
                write_json(output / "artifacts" / iid / "outcome-failure.json", rows[iid])
            write_json(output / "status.json", {"planned": len(ids), "completed": len(rows)})

    await asyncio.gather(*(collect(iid) for iid in ids))
    outcomes = [rows[iid] for iid in ids]
    for name, expected in registration["source_hashes"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Guided quality source changed during the comparison: " + name)
    if list(output.rglob("sft.json")):
        raise ValueError("Quarantined quality diagnostics must not persist training exports")
    write_json(output / "outcomes.json", outcomes)
    write_json(
        output / "summary.json",
        {
            "schema": "quarantined_guided_quality_summary_v1",
            "complete": len(outcomes) == len(ids),
            "planned_source_tasks": len(ids),
            "planned_projection_outcomes": 2 * len(ids),
            "shared_source_generation_counted_once": True,
            "cost": natural_provider_cost(output),
            "accepted": 0,
            "training_qualified_records": 0,
            "no_sft_export": True,
            "no_later_promotion": True,
            "qualification_gates_not_waived": True,
            "scope": "Fresh replay/critic measurement only. Calibration, private expert, eligibility and full admission remain separate prerequisites. No measured pass qualifies a training record.",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure fresh guided trace projections and critic failures without data admission"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "status.json").exists() or (args.output / "artifacts").exists():
            raise ValueError("Never reopen or resume a frozen guided quality comparison")
        asyncio.run(run(args.root, args.output, args.policies))


if __name__ == "__main__":
    main()
