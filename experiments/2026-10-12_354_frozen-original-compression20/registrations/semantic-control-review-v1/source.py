import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
PARENT = BASE / "data/trajectories/glm-w4-automatic-guarded-action-100-v3"
DEST = BASE / "experiments/2026-10-12_354_frozen-original-compression20/registrations/semantic-control-review-v1"
IID = "jsonpath-ng__jsonpath-ng-241"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if DEST.exists():
    raise ValueError("Semantic source-context review already registered")
DEST.mkdir(parents=True)
shutil.copyfile(Path(__file__), DEST / "source.py")
task = next(row for row in map(json.loads, (PARENT / "tasks.jsonl").read_text().splitlines()) if row["instance_id"] == IID)
artifact = PARENT / "artifacts" / IID
judgment = json.loads((artifact / "judging/result.json").read_text())
ledger = [json.loads(line) for line in (artifact / "teacher-0/tools.jsonl").read_text().splitlines()]
comparisons = []
for index, row in enumerate(ledger):
    result = row["result"]
    stdout = result.get("stdout", result.get("details", {}).get("stdout", ""))
    if row["tool"] == "run_command" and "= 0.0 ->" in stdout:
        comparisons.append({"source_index": index, "actual_output_lines": [line for line in stdout.splitlines() if line.startswith("= 0")], "status": result["status"]})
record = {
    "schema": "semantic_negative_control_source_review_v1",
    "registered_at_utc": datetime.now(UTC).isoformat(),
    "instance_id": IID,
    "source_sha256": digest(Path(__file__)),
    "input_hashes": {"tasks": digest(PARENT / "tasks.jsonl"), "judgment": digest(artifact / "judging/result.json"), "production_patch": digest(artifact / "judging/production.diff"), "actual_teacher_tools": digest(artifact / "teacher-0/tools.jsonl")},
    "original_issue": task["problem_statement"],
    "production_patch": (artifact / "judging/production.diff").read_text(),
    "derived_requirements": judgment["eligibility"]["requirements"],
    "observed_comparisons": comparisons,
    "prior_claim": "The float-filter result ['A', 'C'] was treated as a confirmed wrong result and as a required negative control in354–356.",
    "status": "withdrawn_unsupported_negative_control",
    "finding": "The issue contrasts =0 and =0.0 results under the title '[Bug] 0 is not equal to 0.0'. It does not require strict numeric-type exclusion. The reference production change stops truncating non-string floats for an integer filter; its intended contrast retains ['A', 'C'] for the float filter and removes B from the integer filter. The derived claim that integer zero C must not match a float zero filter is unsupported by the issue. An output listed in Reproduce is not automatically the bug; it may be the working contrast.",
    "review_scope": "Manual diagnostic calibration of shared semantics, never a per-record export decision",
    "record_changes": "None: all original judgments, model verdicts, run inputs, outcomes and exports remain immutable. No record is manually approved, removed or rewritten.",
    "affected_claims": ["354 C confirmed false-positive claim", "355 A known-negative claim and retention decision", "356 known-negative selection qualification"],
    "required_shared_correction": "Use the complete original issue as authority; treat generated requirement meanings as hypotheses; distinguish wrong outputs from working contrasts for the same input; gate the revision on unambiguous positive/negative actual execution fixtures.",
}
(DEST / "record.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"status": record["status"], "record": str(DEST / "record.json"), "observed_comparisons": comparisons}, indent=2))
