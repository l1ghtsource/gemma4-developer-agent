import gzip
import json
from pathlib import Path
from statistics import median
from typing import Any

from gemma4_agent.trajectories.contracts import digest, write_json


def fresh_compression_usage(root: Path) -> dict[str, Any]:
    """Count only new compression/review requests, retaining incomplete usage explicitly."""
    totals: dict[str, Any] = {
        "requests": 0,
        "responses": 0,
        "usage_entries": 0,
        "calls_with_complete_usage": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "sum_call_wall_s": 0.0,
    }
    unknown = []
    for directory in sorted(root.glob("artifacts/*/teacher-*/compressed-*")):
        for requests in sorted(directory.rglob("requests.jsonl.gz")):
            stage = requests.parent
            with gzip.open(requests, "rt") as stream:
                request_count = sum(1 for _ in stream)
            provider = stage / "provider.jsonl.gz"
            response_count = 0
            if provider.exists():
                with gzip.open(provider, "rt") as stream:
                    response_count = sum(1 for _ in stream)
            usage = stage / "usage.json"
            calls = json.loads(usage.read_text()).get("calls", []) if usage.exists() else []
            totals["requests"] += request_count
            totals["responses"] += response_count
            totals["usage_entries"] += len(calls)
            missing = request_count != response_count or response_count != len(calls)
            for call in calls:
                complete_call = True
                row = call.get("usage", {})
                for key in ("prompt_tokens", "completion_tokens"):
                    value = row.get(key)
                    if isinstance(value, int) and value >= 0:
                        totals[key] += value
                    else:
                        missing = True
                        complete_call = False
                wall = call.get("wall_s")
                if isinstance(wall, (int, float)) and wall >= 0:
                    totals["sum_call_wall_s"] += wall
                else:
                    missing = True
                    complete_call = False
                if complete_call:
                    totals["calls_with_complete_usage"] += 1
            if missing:
                unknown.append(
                    {
                        "stage": str(stage.relative_to(root)),
                        "requests": request_count,
                        "responses": response_count,
                        "usage_calls": len(calls),
                    }
                )
    return dict(totals) | {
        "unknown": unknown,
        "complete_fresh_cost": not unknown,
        "inherited_teacher_judgment_excluded": True,
        "wall_scope": "Sum of request latencies including queue time, not GPU-hours or API price",
    }


def compression_failure_reasons(outcome: dict[str, Any]) -> list[str]:
    """Keep failure classes separate; multiple attempts can have different causes."""
    reasons = set()
    for original in outcome.get("attempts", []):
        if original.get("compression_preflight", {}).get("passed") is False:
            reasons.add("preflight")
        for attempt in original.get("compressions", []):
            if attempt.get("budget", {}).get("passed") is False:
                reasons.add("budget")
            error = str(attempt.get("error") or "").lower()
            if not error:
                continue
            if "semantic" in error or "review" in error:
                reasons.add("semantic_review")
            elif "source indices" in error or "coverage" in error or "retained" in error:
                reasons.add("selection_or_coverage")
            elif "budget" in error or "exceeded" in error or "limit" in error:
                reasons.add("budget")
            elif "verification" in error or "native" in error:
                reasons.add("native_verification")
            elif "replay" in error or "tool" in error:
                reasons.add("replay_or_tool")
            else:
                reasons.add("other")
    return sorted(reasons) or ["other"]


def compression_arm_report(root: Path, ids: list[str], require_complete: bool) -> dict[str, Any]:
    outcomes = {}
    for iid in ids:
        path = root / "artifacts" / iid / "result.json"
        if path.exists():
            outcomes[iid] = json.loads(path.read_text())
    if require_complete and len(outcomes) != len(ids):
        raise ValueError("Fixed cohort has unfinished outcomes")
    audit = json.loads((root / "sft-audit.json").read_text())
    accepted = {
        json.loads(line)["instance_id"]
        for line in (root / "sft-audited.jsonl").read_text().splitlines()
    }
    producer = {iid for iid, row in outcomes.items() if row["accepted"]}
    if not accepted <= producer or not accepted <= set(ids):
        raise ValueError("Audited export contains an unregistered or unaccepted identity")
    if audit["accepted"] != len(accepted) or audit["completed"] != len(outcomes):
        raise ValueError("Audit denominator differs from observed fixed outcomes")
    first = 0
    budgets = []
    for iid in accepted:
        attempts = [
            c for original in outcomes[iid]["attempts"] for c in original.get("compressions", [])
        ]
        if attempts and attempts[0].get("verified"):
            first += 1
        successful = next((c for c in attempts if c.get("verified") and c.get("budget")), None)
        if successful is None:
            raise ValueError("Audited acceptance lacks a verified budgeted replay")
        budgets.append(successful["budget"])
    return {
        "planned": len(ids),
        "completed": len(outcomes),
        "pending_ids": [iid for iid in ids if iid not in outcomes],
        "producer_accepted": len(producer),
        "audit_accepted": len(accepted),
        "accepted_ids": [iid for iid in ids if iid in accepted],
        "first_compression_attempt_accepted": first,
        "any_compression_attempt_accepted": len(accepted),
        "additional_audit_rejections": audit["additional_audit_rejections"],
        "rejected_ids_and_reasons": {
            iid: compression_failure_reasons(outcomes[iid])
            for iid in ids
            if iid in outcomes and iid not in accepted
        },
        "accepted_sequence_tokens_median": median(row["sequence_tokens"] for row in budgets)
        if budgets
        else None,
        "accepted_virtual_l4_seconds_median": median(row["virtual_l4_s"] for row in budgets)
        if budgets
        else None,
        "fresh_provider_usage": fresh_compression_usage(root),
        "audit_sha256": digest(root / "sft-audit.json"),
        "export_sha256": digest(root / "sft-audited.jsonl"),
        "manifest_full_cohort_complete": audit["complete"],
    }


def compare_compression_experiment(
    experiment: Path, output: Path, control: str = "A", *, require_complete: bool = True
) -> dict[str, Any]:
    """Compare all registered fixed IDs without selecting records or mutating run outcomes."""
    run = json.loads((experiment / "run.json").read_text())
    ids = json.loads((experiment / "splits/task_ids.json").read_text())
    if (
        not ids
        or len(set(ids)) != len(ids)
        or digest(experiment / "splits/task_ids.json") != run["task_ids_sha256"]
    ):
        raise ValueError("Registered task IDs changed or contain duplicates")
    if control not in run["arms"]:
        raise ValueError("Comparison control is absent from the registration")
    reports = {
        name: compression_arm_report(Path(arm["root"]), ids, require_complete)
        for name, arm in run["arms"].items()
    }
    baseline = set(reports[control]["accepted_ids"])
    for row in reports.values():
        accepted = set(row["accepted_ids"])
        row["gains_vs_control"] = [iid for iid in ids if iid in accepted - baseline]
        row["losses_vs_control"] = [iid for iid in ids if iid in baseline - accepted]
    result = {
        "schema": "matched_frozen_compression_comparison_v1",
        "run_sha256": digest(experiment / "run.json"),
        "task_ids_sha256": digest(experiment / "splits/task_ids.json"),
        "control": control,
        "planned_outcomes": len(ids) * len(reports),
        "completed_outcomes": sum(row["completed"] for row in reports.values()),
        "no_manual_record_selection": True,
        "arms": reports,
        "scope": "Adaptive frozen-original teacher-data comparison, not blind solving or Gemma/L4 certification",
    }
    write_json(output, result)
    return result
