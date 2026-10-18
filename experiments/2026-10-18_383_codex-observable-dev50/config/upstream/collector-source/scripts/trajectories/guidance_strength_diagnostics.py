import argparse
import asyncio
import fcntl
import json
from pathlib import Path

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import require_guided_diagnostic_settings
from gemma4_agent.trajectories.guided_quality_diagnostics import diagnose_guidance_quality_task
from gemma4_agent.trajectories.native_preparation import preparation_profile
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost

GUIDANCE_MODES = ("reference_solution", "reference_strategy")


async def run(root: Path, output: Path, policies: Path) -> None:
    registration = json.loads((output / "registration.json").read_bytes())
    if (
        registration["scope"] != "quarantined_guidance_strength_comparison"
        or registration["diagnostic_only"] is not True
        or registration["training_export_authorized"] is not False
        or registration["no_later_promotion"] is not True
        or registration["guidance_modes"] != list(GUIDANCE_MODES)
        or registration["thought_retention"] != "all"
    ):
        raise ValueError("Guidance comparison cannot admit training records or omit thoughts")
    pins = registration["source_hashes"]
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Pinned guidance comparison source changed: " + name)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Guidance comparison cohort changed")
    ids = registration["ids"]
    if not ids or len(ids) > 6 or len(set(ids)) != len(ids):
        raise ValueError("Guidance comparison requires one to six unique frozen IDs")
    if not 1 <= registration["workers"] <= 2:
        raise ValueError("Guidance comparison permits at most two task-arm workers")
    settings = {}
    for mode in GUIDANCE_MODES:
        value = NaturalSettings.model_validate(registration["generation_settings"][mode])
        require_guided_diagnostic_settings(value)
        if value.teaching_mode != mode:
            raise ValueError("Guidance arm and actual teaching mode disagree")
        settings[mode] = value
    control = settings["reference_solution"].model_dump(exclude={"teaching_mode"})
    if settings["reference_strategy"].model_dump(exclude={"teaching_mode"}) != control:
        raise ValueError("Guidance arms must share all generation settings except teaching mode")
    tasks = {
        row["instance_id"]: row
        for row in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    if any(iid not in tasks for iid in ids):
        raise ValueError("Guidance comparison task is absent from the pinned cohort")
    native_preparation = preparation_profile(registration["native_preparation_profile"])
    semaphore = asyncio.Semaphore(registration["workers"])
    rows = {}

    async def collect(mode: str, iid: str) -> None:
        async with semaphore:
            directory = output / "artifacts" / (mode + "--" + iid)
            try:
                rows[mode, iid] = await diagnose_guidance_quality_task(
                    root,
                    tasks[iid],
                    settings[mode],
                    directory,
                    policies,
                    native_preparation=native_preparation,
                )
            except Exception as exc:
                rows[mode, iid] = {
                    "instance_id": iid,
                    "teaching_mode": mode,
                    "accepted": False,
                    "training_qualified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "outcome-failure.json", rows[mode, iid])
            write_json(output / "status.json", {"planned": 2 * len(ids), "completed": len(rows)})

    await asyncio.gather(*(collect(mode, iid) for iid in ids for mode in GUIDANCE_MODES))
    for name, expected in pins.items():
        if digest(Path(name)) != expected:
            raise ValueError("Guidance comparison source changed during execution: " + name)
    if list(output.rglob("sft.json")):
        raise ValueError("Quarantined guidance diagnostics cannot export training data")
    outcomes = [rows[mode, iid] for iid in ids for mode in GUIDANCE_MODES]
    if any(
        row.get("accepted") is not False or row.get("training_qualified") is not False
        for row in outcomes
    ):
        raise ValueError("Guidance diagnostics cannot promote any source or projection")
    write_json(output / "outcomes.json", outcomes)
    write_json(
        output / "summary.json",
        {
            "schema": "quarantined_guidance_strength_summary_v1",
            "complete": len(outcomes) == 2 * len(ids),
            "planned_task_arm_outcomes": 2 * len(ids),
            "accepted": 0,
            "training_qualified_records": 0,
            "no_sft_export": True,
            "no_later_promotion": True,
            "qualification_gates_not_waived": True,
            "cost": natural_provider_cost(output),
            "scope": "Fresh guidance/native/replay/quality diagnostic. Every source remains permanently unqualified; eligibility, private expert and full admission remain separate prerequisites.",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare full reference against a short private investigation instruction"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "artifacts").exists() or (args.output / "status.json").exists():
            raise ValueError("Never reopen a frozen guidance comparison")
        asyncio.run(run(args.root, args.output, args.policies))


if __name__ == "__main__":
    main()
