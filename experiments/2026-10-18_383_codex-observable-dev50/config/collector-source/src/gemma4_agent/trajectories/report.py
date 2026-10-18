import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.audit import usage_cost
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.pipeline import validate_inputs


def eligibility_funnel(root: Path, tasks: list[dict[str, Any]]) -> dict[str, int]:
    """Keep technical judgment failures distinct from evidenced task exclusions."""
    counts: Counter[str] = Counter()
    for task in tasks:
        directory = root / "artifacts" / task["instance_id"]
        judgment_path = directory / "judging/result.json"
        checkpoint = directory / "result.json"
        if not judgment_path.exists():
            counts["before_judgment_failure" if checkpoint.exists() else "pending"] += 1
            continue
        judgment = json.loads(judgment_path.read_text())
        if checkpoint.exists():
            result = json.loads(checkpoint.read_text())
            if result.get("judging") and result["judging"]["result_sha256"] != digest(
                judgment_path
            ):
                raise ValueError("Eligibility funnel evidence differs from its checkpoint")
        if judgment["accepted"]:
            category = "eligible"
        elif judgment.get("operational_judging_failure"):
            category = "operational_judging_failure"
        elif judgment.get("exclusion_category") in {"solution_disclosed", "unsupported_patch"}:
            category = "excluded_" + judgment["exclusion_category"]
        else:
            category = "unclassified_judgment_failure"
        counts[category] += 1
    return dict(counts)


def collection_report(root: Path, *, require_complete: bool = False) -> dict[str, Any]:
    config, manifest = validate_inputs(root)
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    audit_path = root / "sft-audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    audited_ids = set()
    if audit is not None:
        target = root / "sft-audited.jsonl"
        if digest(target) != audit["sft_sha256"]:
            raise ValueError("Audited export changed")
        audited_ids = {json.loads(line)["instance_id"] for line in target.read_text().splitlines()}
        if len(audited_ids) != audit["accepted"]:
            raise ValueError("Duplicate or missing audited SFT identity")
        if audited_ids - {task["instance_id"] for task in tasks}:
            raise ValueError("Audited export contains a task outside the frozen cohort")
    rows: list[dict[str, Any]] = []
    for task in tasks:
        checkpoint = root / "artifacts" / task["instance_id"] / "result.json"
        result = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        if result is not None and result["instance_id"] != task["instance_id"]:
            raise ValueError("Collection checkpoint has a different task identity")
        rows.append(
            {
                "instance_id": task["instance_id"],
                "repo": task["repo"],
                "observed": result is not None,
                "accepted_by_producer": bool(result and result["accepted"]),
                "accepted_by_audit": task["instance_id"] in audited_ids,
                "outcome": "pending"
                if result is None
                else "accepted"
                if task["instance_id"] in audited_ids
                else "audit_pending"
                if result["accepted"] and not (audit and audit["complete"])
                else "rejected",
                "attempts": result["attempts"] if result else [],
                "error": result.get("error") if result else None,
                "wall_s": result.get("wall_s") if result else None,
                "judging": result.get("judging") if result else None,
                "skip_reason": result.get("skip_reason") if result else None,
            }
        )
    completed = [row for row in rows if row["observed"]]
    attempts = [attempt for row in completed for attempt in row["attempts"]]
    compressions = [short for attempt in attempts for short in attempt["compressions"]]
    first = sum(bool(row["attempts"] and row["attempts"][0].get("verified")) for row in completed)
    any_attempt = sum(
        any(attempt.get("verified") for attempt in row["attempts"]) for row in completed
    )
    complete = len(completed) == config.tasks and bool(audit and audit["complete"])
    if require_complete and not complete:
        raise ValueError("Final report requires all planned outcomes and a completed export audit")
    try:
        cost = usage_cost(root)
    except (EOFError, OSError) as exc:
        cost = {"complete_cost": False, "journal_read_error": str(exc), "additional_usage": None}
    report = {
        "schema": "verified_teacher_collection_report_v1",
        "complete": complete,
        "planned": config.tasks,
        "completed": len(completed),
        "pending": config.tasks - len(completed),
        "teacher_attempts_completed": len(attempts),
        "teacher_success_first_attempt": first,
        "teacher_success_any_attempt": any_attempt,
        "teacher_any_attempt_yield_all_planned": any_attempt / config.tasks,
        "compression_attempts_completed": len(compressions),
        "compression_budget_rejections": sum(
            bool(short.get("budget") and not short["budget"]["passed"]) for short in compressions
        ),
        "compression_errors": sum(bool(short.get("error")) for short in compressions),
        "verified_replay_attempts": sum(bool(short.get("verified")) for short in compressions),
        "accepted_by_producer": sum(row["accepted_by_producer"] for row in rows),
        "accepted_by_audit": len(audited_ids) if audit is not None else None,
        "sft_yield_all_planned": len(audited_ids) / config.tasks if audit is not None else None,
        "sft_retention_of_teacher_solved_tasks": len(audited_ids) / any_attempt
        if audit is not None and any_attempt
        else None,
        "n_families": manifest["n_families"],
        "license_counts": dict(
            Counter(binding["license"] for binding in manifest["bindings"].values())
        ),
        "provider_cost": cost,
        "audit": audit,
        "per_item": rows,
        "scope": "Fixed mined development cohort; retries are not pass@1. Unfinished tasks retain the planned denominator. Accepted replay does not measure Gemma solve quality or certify L4.",
    }
    if config.mode == "reference_guided":
        report.update(
            mode=config.mode,
            teacher_attempts_completed=None,
            teacher_success_first_attempt=None,
            teacher_success_any_attempt=None,
            teacher_any_attempt_yield_all_planned=None,
            sft_retention_of_teacher_solved_tasks=None,
            reference_verified_tasks=any_attempt,
            guided_plan_attempts_completed=len(compressions),
            guided_plan_first_attempt_success=sum(
                bool(
                    row["attempts"]
                    and row["attempts"][0]["compressions"]
                    and row["attempts"][0]["compressions"][0].get("verified")
                )
                for row in completed
            ),
            scope="Reference-guided privileged distillation, not blind teacher pass@1; all100 fixed IDs retained. No Gemma or real L4 quality claim.",
        )
    elif config.mode == "reference_rollout":
        report.update(
            mode=config.mode,
            alignment_accepted=sum(
                bool(row["judging"] and row["judging"]["accepted"]) for row in completed
            ),
            alignment_skipped=sum(
                bool(row["judging"] and not row["judging"]["accepted"]) for row in completed
            ),
            teacher_causal_qualified_tasks=sum(
                any(attempt.get("causal_qualified") for attempt in row["attempts"])
                for row in completed
            ),
            teacher_causal_qualified_attempts=sum(
                bool(attempt.get("causal_qualified")) for attempt in attempts
            ),
            scope="Privileged actual teacher rollouts after issue/patch judgment, dependency-closed compression and causal replay; not blind teacher pass@1. All100 IDs, costs and skips retained. No Gemma training/deployment quality claim.",
        )
        if config.version in {"teacher_factory_v6", "teacher_factory_v7"}:
            report["eligibility_funnel"] = eligibility_funnel(root, tasks)
    return report


def record_experiment(
    root: Path, experiment: Path, *, require_complete: bool = False
) -> dict[str, Any]:
    report = collection_report(root, require_complete=require_complete)
    registration = json.loads((experiment / "run.json").read_text())
    if Path(registration["cohort_root"]).resolve() != root.resolve():
        raise ValueError("Experiment is registered for a different collection")
    metrics = json.loads((experiment / "metrics.json").read_text())
    metrics.update(
        status="done" if report["complete"] else metrics["status"],
        incomplete=not report["complete"],
        planned=report["planned"],
        completed=report["completed"],
        accepted=report["accepted_by_audit"],
        derived={key: value for key, value in report.items() if key != "per_item"},
        decision=("keep" if report["accepted_by_audit"] else "reject")
        if report["complete"]
        else "pending",
    )
    if report["complete"] and metrics.get("finished_at_utc") is None:
        metrics["finished_at_utc"] = datetime.now(UTC).isoformat()
    write_json(experiment / "metrics.json", metrics)
    (experiment / "per_item.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in report["per_item"])
    )
    return {key: value for key, value in report.items() if key != "per_item"}
