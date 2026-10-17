import asyncio
import json
import time
from pathlib import Path

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.handoff_quality_diagnostics import diagnose_handoff_quality_task
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_report import natural_provider_cost

ROOT = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
BASE = ROOT / ".runtime/diagnostics/teacher-factory/20261014/natural-restart"
JOB = BASE / "current-guided-pipeline50-v1"
ARM = JOB / "measurement"
PARENT = ROOT / "data/trajectories/glm-w4-causal-reasoning-1000-v1"
SOURCE = BASE / "guided-teaching-source-v25"


async def run() -> None:
    with (ARM / "controller.lock").open("x"):
        registration = json.loads((ARM / "registration.json").read_bytes())
        assert registration["scope"] == "current_guided_pipeline50_permanent_quarantine"
        assert registration["diagnostic_only"] and not registration["training_export_authorized"]
        assert registration["no_later_promotion"] and registration["source_method"] == "joint"
        assert registration["source_completion_limit"] == 8192
        ids = registration["ids"]
        assert len(ids) == len(set(ids)) == 50 and registration["workers"] == 2
        assert not (ARM / "artifacts").exists() and not (ARM / "status.json").exists()
        for name, expected in registration["source_hashes"].items():
            assert digest(Path(name)) == expected, name
        assert digest(PARENT / "manifest.json") == registration["parent_manifest_sha256"]
        tasks = {t["instance_id"]: t for t in map(json.loads, (PARENT / "tasks.jsonl").read_text().splitlines())}
        assert all(iid in tasks and Path(iid).name == iid for iid in ids)
        settings = NaturalSettings.model_validate(registration["generation_settings"])
        rows = {}
        semaphore = asyncio.Semaphore(2)
        started = time.monotonic()

        async def collect(iid: str) -> None:
            async with semaphore:
                directory = ARM / "artifacts" / (iid + "__joint")
                try:
                    row = await diagnose_handoff_quality_task(
                        PARENT, tasks[iid], settings, directory,
                        SOURCE / "src/gemma4_agent/trajectories/prompts", "joint",
                    )
                except Exception as exc:
                    row = {"instance_id": iid, "source_method": "joint", "accepted": False,
                           "training_qualified": False, "error": f"{type(exc).__name__}: {exc}"}
                    directory.mkdir(parents=True, exist_ok=True)
                    write_json(directory / "outcome-failure.json", row)
                rows[iid] = row
                write_json(ARM / "status.json", {
                    "planned": 50, "completed": len(rows), "elapsed_seconds": time.monotonic() - started,
                    "complete_budget_native": sum(r.get("source", {}).get("first_complete_budget_native_attempt") is not None for r in rows.values()),
                    "all_measured_checks_passed": sum(any(v.get("all_measured_checks_passed") for v in r.get("variants", [])) for r in rows.values()),
                    "training_qualified": 0,
                })

        await asyncio.gather(*(collect(iid) for iid in ids))
        for name, expected in registration["source_hashes"].items():
            assert digest(Path(name)) == expected, name
        outcomes = [rows[iid] for iid in ids]
        assert not list(ARM.rglob("sft.json"))
        assert all(r["accepted"] is False and r["training_qualified"] is False for r in outcomes)
        write_json(ARM / "outcomes.json", outcomes)
        write_json(ARM / "summary.json", {
            "schema": "current_guided_pipeline50_producer_summary_v1", "complete": True,
            "planned": 50, "completed": len(outcomes), "cost": natural_provider_cost(ARM),
            "complete_budget_native": sum(r.get("source", {}).get("first_complete_budget_native_attempt") is not None for r in outcomes),
            "all_measured_checks_passed": sum(any(v.get("all_measured_checks_passed") for v in r.get("variants", [])) for r in outcomes),
            "qualified_records": 0, "no_sft_export": True, "no_later_promotion": True,
            "eligibility_and_private_expert_unassessed": True, "calibration_failed_unwaived": True,
            "manual_semantic_inspection_pending": True, "independent_completed_audit_pending": True,
            "factory_wall_seconds": time.monotonic() - started,
        })


if __name__ == "__main__":
    asyncio.run(run())
