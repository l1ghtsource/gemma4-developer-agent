import argparse
import asyncio
import fcntl
import json
from pathlib import Path

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_factory import collect_natural_task
from gemma4_agent.trajectories.natural_report import finalize_natural


async def run(args: argparse.Namespace) -> None:
    registration = json.loads((args.output / "registration.json").read_text())
    for name, expected in registration["source_hashes"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Frozen natural source changed: " + name)
    settings = NaturalSettings.model_validate(registration["settings"])
    ids = registration["ids"]
    tasks = {
        t["instance_id"]: t
        for t in map(json.loads, (args.root / "tasks.jsonl").read_text().splitlines())
    }
    if registration["parent_manifest_sha256"] != digest(args.root / "manifest.json"):
        raise ValueError("Pinned parent cohort changed")
    if not registration["diagnostic_only"] and registration.get("diagnostic_experts"):
        raise ValueError("Research cannot reuse diagnostic expert outcomes")
    for iid, hashes in registration.get("copied_expert_hashes", {}).items():
        directory = Path(registration["diagnostic_experts"][iid])
        for name, expected in hashes.items():
            if digest(directory / name) != expected:
                raise ValueError("Pinned diagnostic expert changed: " + iid + "/" + name)
    semaphore = asyncio.Semaphore(registration["workers"])
    outcomes = []

    async def collect(iid: str) -> None:
        async with semaphore:
            reuse = registration.get("diagnostic_experts", {}).get(iid)
            result = await collect_natural_task(
                args.root,
                tasks[iid],
                settings,
                args.output / "artifacts" / iid,
                args.policies,
                diagnostic_expert=Path(reuse) if reuse else None,
                diagnostic_only=registration["diagnostic_only"],
            )
            outcomes.append(result)
            write_json(
                args.output / "status.json",
                {
                    "planned": len(ids),
                    "completed": len(outcomes),
                    "accepted": sum(r["accepted"] for r in outcomes),
                    "diagnostic_only": registration["diagnostic_only"],
                },
            )

    await asyncio.gather(*(collect(iid) for iid in ids))
    write_json(args.output / "outcomes.json", outcomes)
    await asyncio.to_thread(
        finalize_natural, args.root, args.output, args.policies, args.output / "final-audit"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect actual public-prefix reasoning after private expert solving"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "status.json").exists() or list(
            (args.output / "artifacts").glob("*/result.json")
        ):
            raise ValueError("Never duplicate or silently resume a frozen natural campaign")
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
