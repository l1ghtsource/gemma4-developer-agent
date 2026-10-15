import asyncio
import fcntl
import json
import sys
import time
from pathlib import Path

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_factory import collect_natural_task
from gemma4_agent.trajectories.natural_report import finalize_natural
from gemma4_agent.trajectories.pipeline import validate_inputs

output = Path(sys.argv[1])
registration = json.loads((output / "registration.json").read_text())
parent = Path(registration["parent_root"])
experiment = Path(registration["experiment_root"])
policies = Path(registration["policies"])


def state(stage: str, **details: object) -> None:
    write_json(output / "gate-state.json", {"stage": stage, **details})


def preflight() -> None:
    for path, expected in registration["source_hashes"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Frozen input changed: " + path)
    _, manifest = validate_inputs(parent)
    if digest(parent / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Parent cohort changed")
    source_order = [
        json.loads(line)["instance_id"]
        for line in (parent / "tasks.jsonl").read_text().splitlines()
    ]
    if registration["ids"] != source_order[:24]:
        raise ValueError("Pilot must preserve the declared source-order prefix")
    for mode in registration["arms"]:
        arm = json.loads((output / ("arm-" + mode) / "registration.json").read_text())
        if (
            arm["ids"] != registration["ids"]
            or arm["diagnostic_only"]
            or arm.get("diagnostic_experts")
            or arm.get("copied_expert_hashes")
        ):
            raise ValueError("Research cannot reuse diagnostic outcomes or change IDs")
        NaturalSettings.model_validate(arm["settings"])
    if (
        len({manifest["bindings"][iid]["family"] for iid in registration["ids"]})
        != registration["families"]
    ):
        raise ValueError("Family denominator changed")


async def run() -> None:
    tasks = {
        t["instance_id"]: t
        for t in map(json.loads, (parent / "tasks.jsonl").read_text().splitlines())
    }
    semaphore = asyncio.Semaphore(registration["workers"])
    results: dict[str, list[dict]] = {mode: [] for mode in registration["arms"]}

    async def collect(mode: str, iid: str) -> None:
        async with semaphore:
            arm = output / ("arm-" + mode)
            settings = NaturalSettings.model_validate(
                json.loads((arm / "registration.json").read_text())["settings"]
            )
            row = await collect_natural_task(
                parent,
                tasks[iid],
                settings,
                arm / "artifacts" / iid,
                policies,
                diagnostic_only=False,
            )
            results[mode].append(row)
            progress = {
                m: {
                    "planned": 24,
                    "completed": len(rows),
                    "accepted": sum(x["accepted"] for x in rows),
                }
                for m, rows in results.items()
            }
            write_json(arm / "status.json", {**progress[mode], "diagnostic_only": False})
            state("paired_fresh_collection", planned=48, progress=progress)

    state("paired_fresh_collection", planned=48, workers=registration["workers"])
    await asyncio.gather(
        *(collect(mode, iid) for iid in registration["ids"] for mode in registration["arms"])
    )
    reports = {}
    for mode in registration["arms"]:
        arm = output / ("arm-" + mode)
        write_json(arm / "outcomes.json", results[mode])
        reports[mode] = await asyncio.to_thread(
            finalize_natural, parent, arm, policies, arm / "final-audit"
        )
    items = []
    for iid in registration["ids"]:
        for mode in registration["arms"]:
            items.append({"arm": mode, **next(r for r in results[mode] if r["instance_id"] == iid)})
    (experiment / "per_item.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    write_json(
        experiment / "metrics.json",
        {
            "schema_version": "experiment_v2",
            "status": "completed_requires_independent_analysis",
            "incomplete": False,
            "planned": 48,
            "completed": 48,
            "arms": reports,
            "finished_at_utc_unix": time.time(),
            "no_training": True,
            "no_student_benefit_measured": True,
        },
    )
    state("paired_collection_complete_requires_independent_analysis", planned=48)


preflight()
if "--check" in sys.argv:
    print(json.dumps({"actual_imports_and_pins_passed": True, "planned": 48, "no_inference": True}))
else:
    with (output / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "gate-state.json").exists() or any(
            (output / ("arm-" + mode) / "artifacts").exists() for mode in registration["arms"]
        ):
            raise ValueError("Never restart or duplicate a frozen campaign")
        try:
            asyncio.run(run())
        except BaseException as exc:
            state("failed", error=type(exc).__name__ + ": " + str(exc))
            raise
