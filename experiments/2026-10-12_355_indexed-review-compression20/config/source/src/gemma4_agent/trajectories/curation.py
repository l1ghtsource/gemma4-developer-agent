import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, write_json


def checked_manual_review(path: Path, record_path: Path) -> dict[str, Any]:
    """Bind a human decision to every inspected byte, including held records."""
    review = json.loads(path.read_text())
    record = json.loads(record_path.read_text())
    if (
        review["schema"] != "manual_causal_trace_review_v1"
        or review["instance_id"] != record["instance_id"]
        or review["teacher_attempt"] != record["teacher_attempt"]
        or review["compression_attempt"] != record["compression_attempt"]
        or review["automatic_acceptance"] is not True
    ):
        raise ValueError("Manual review identity differs from the automatic record")
    for source, field in [
        (record_path, "source_record_sha256"),
        (record_path.parent / "tools.jsonl", "source_tools_sha256"),
        (record_path.parent / "evidence-plan.json", "source_evidence_plan_sha256"),
        (record_path.parent / "patch.diff", "source_patch_sha256"),
    ]:
        if digest(source) != review[field]:
            raise ValueError("Manually inspected artifact changed: " + source.name)
    if review["manual_decision"] not in {"hold", "approve_pending_complete_audit"}:
        raise ValueError("Unknown manual curation decision")
    if not review["review_scope"] or not isinstance(review["findings"], list):
        raise ValueError("Missing manual review scope or findings")
    if review["manual_decision"] == "hold" and not review["findings"]:
        raise ValueError("Held records require an explicit reason")
    if review["manual_decision"] == "approve_pending_complete_audit" and (
        review.get("semantic_review_passed") is not True or review["findings"]
    ):
        raise ValueError("Semantic approval requires a completed review without held findings")
    return review


def curate_export(root: Path, reviews: Path, output: Path, experiment: Path) -> dict[str, Any]:
    """Emit a separate subset only after all outcomes, independent audit and human decisions."""
    if output.exists():
        raise ValueError("Preserve prior curation; use a fresh output directory")
    root = root.resolve()
    run_path = experiment / "run.json"
    registration = json.loads(run_path.read_text())
    if Path(registration["cohort_root"]).resolve() != root:
        raise ValueError("Experiment registration belongs to another collection")
    manifest = json.loads((root / "manifest.json").read_text())
    tasks_path = root / "tasks.jsonl"
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines()]
    if (
        digest(tasks_path) != manifest["tasks_sha256"]
        or digest(root / "config.json") != manifest["config_sha256"]
        or len({row["instance_id"] for row in tasks}) != len(tasks)
    ):
        raise ValueError("Curation found changed or duplicate cohort inputs")
    for name, expected in manifest.get("policy_hashes", {}).items():
        if digest(root / "policy" / name) != expected:
            raise ValueError("Curation found a changed collection policy: " + name)
    audit_path = root / "sft-audit.json"
    audited_path = root / "sft-audited.jsonl"
    audit = json.loads(audit_path.read_text())
    if not audit["complete"] or audit["completed"] != len(tasks) or audit["planned"] != len(tasks):
        raise ValueError("Manual export requires a complete independent audit of all outcomes")
    if digest(audited_path) != audit["sft_sha256"]:
        raise ValueError("Independent audited export changed")
    audited = {
        row["instance_id"]: row for row in map(json.loads, audited_path.read_text().splitlines())
    }
    if len(audited) != audit["accepted"] or set(audited) - {row["instance_id"] for row in tasks}:
        raise ValueError("Audited records contain duplicate or foreign identities")
    selected = []
    decisions = []
    automatic_ids = set()
    for task in tasks:
        iid = task["instance_id"]
        directory = root / "artifacts" / iid
        checkpoint = directory / "result.json"
        outcome = json.loads(checkpoint.read_text())
        if outcome["instance_id"] != iid:
            raise ValueError("Completed outcome belongs to another task")
        if not outcome["accepted"]:
            if iid in audited:
                raise ValueError("Audited identity was not accepted by the producer")
            continue
        automatic_ids.add(iid)
        record_path = Path(outcome["sft"])
        record_path.resolve().relative_to(directory.resolve())
        review_path = reviews / f"{iid}.json"
        if not review_path.is_file():
            raise ValueError("Missing human review for automatic acceptance: " + iid)
        review = checked_manual_review(review_path, record_path)
        record = json.loads(record_path.read_text())
        if record["cohort_sha256"] != digest(root / "manifest.json"):
            raise ValueError("Manually inspected record belongs to a different cohort")
        if iid in audited and audited[iid] != record:
            raise ValueError("Audited record differs from manually inspected source")
        approved = review["manual_decision"] == "approve_pending_complete_audit" and iid in audited
        if approved:
            selected.append(record)
        decisions.append(
            {
                "instance_id": iid,
                "manual_decision": review["manual_decision"],
                "approved_for_training": approved,
                "accepted_by_independent_audit": iid in audited,
                "review_sha256": digest(review_path),
                "source_record_sha256": digest(record_path),
                "outcome_sha256": digest(checkpoint),
                "findings": review["findings"],
            }
        )
    if {path.stem for path in reviews.glob("*.json")} != automatic_ids:
        raise ValueError("Human review must cover exactly every automatic acceptance")
    if not selected:
        raise ValueError("No manually approved, independently audited trajectory exists")
    output.mkdir(parents=True)
    target = output / "sft-manual-approved.jsonl"
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    report = {
        "schema": "manually_approved_teacher_sft_v1",
        "complete": True,
        "planned": len(tasks),
        "completed": len(tasks),
        "automatic_accepted": len(automatic_ids),
        "independent_audit_accepted": len(audited),
        "manually_reviewed": len(decisions),
        "manually_approved": len(selected),
        "approved_yield_all_planned": len(selected) / len(tasks),
        "dataset_sha256": digest(target),
        "automatic_audit_sha256": digest(audit_path),
        "audited_dataset_sha256": digest(audited_path),
        "experiment_registration_sha256": digest(run_path),
        "cohort_sha256": digest(root / "manifest.json"),
        "provider_cost": audit["provider_cost"],
        "decisions": decisions,
        "real_l4_qualified": False,
        "scope": "Reference-aware offline distillation. Human decisions retain exact source hashes; all automatic/held outputs remain unchanged. Yield is not blind/Gemma quality, a retry pass@1 metric or a real L4 certificate.",
    }
    write_json(output / "provenance.json", report)
    return report
