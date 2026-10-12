import json
import shutil
from pathlib import Path

from gemma4_agent.trajectories.comparison import fresh_compression_usage
from gemma4_agent.trajectories.contracts import digest, write_json


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
DIAG = BASE / ".runtime/diagnostics/teacher-factory/20261012/compression-refinement"
ROOT = DIAG / "capability-enum-v1"
DEST = BASE / "experiments/2026-10-12_356_evidence-review-compression100/registrations/technical-enum-v1"
if DEST.exists():
    raise ValueError("Technical summary already registered")
DEST.mkdir(parents=True)
shutil.copyfile(Path(__file__), DEST / "source.py")
inputs = {
    "input-registration.json": DIAG / "enum-capability-registration.json",
    "audit.json": ROOT / "sft-audit.json",
    "cpu-registration.json": DIAG / "enum-schema-v1/registration.json",
    "cpu-grammar.json": DIAG / "enum-schema-v1/grammar-result.json",
}
for name, source in inputs.items():
    shutil.copyfile(source, DEST / name)
ids = json.loads((DIAG / "enum-capability-ids.json").read_text())
registration = {"schema": "enum_capability_read_only_summary_v1", "source_sha256": digest(Path(__file__)), "inputs": {str(p): digest(p) for p in inputs.values()}, "outcome_hashes": {iid: digest(ROOT / "artifacts" / iid / "result.json") for iid in ids}, "analysis_implementation": "Pinned comparison/contracts modules in the full356 source snapshot", "diagnostic_only": True}
write_json(DEST / "registration.json", registration)
outcomes = {}
for iid in ids:
    row = json.loads((ROOT / "artifacts" / iid / "result.json").read_text())
    attempts = [c for original in row["attempts"] for c in original.get("compressions", [])]
    outcomes[iid] = {"accepted": row["accepted"], "compression_attempts": len(attempts), "first_compression_accepted": bool(attempts and attempts[0].get("verified")), "errors": [c["error"] for c in attempts if c.get("error")]}
summary = {"schema": "enum_real_replay_capability_summary_v1", "planned": 4, "completed": 4, "accepted": sum(row["accepted"] for row in outcomes.values()), "outcomes": outcomes, "fresh_provider_usage": fresh_compression_usage(ROOT), "training_records_from_fixture": 0, "inherited_unknown_cost": "Parent353 two interrupted requests remain separate"}
write_json(DEST / "summary.json", summary)
print(json.dumps({"accepted": summary["accepted"], "fresh_usage": summary["fresh_provider_usage"]}, indent=2))
