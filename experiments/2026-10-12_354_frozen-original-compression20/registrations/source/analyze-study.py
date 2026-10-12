import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
EXP = BASE / "experiments/2026-10-12_354_frozen-original-compression20"
RUN = json.loads((EXP / "run.json").read_text())
SELECTED = json.loads((EXP / "splits/selected20.json").read_text())
IDS = json.loads((EXP / "splits/task_ids.json").read_text())
assert IDS == SELECTED["source_order_ids"] and len(IDS) == 20
CONTROLS = set(SELECTED["retention_control_ids"])
LOSSES = set(SELECTED["compression_loss_ids"])
assert len(CONTROLS) == len(LOSSES) == 10 and set(IDS) == CONTROLS | LOSSES


def fresh_usage(root: Path) -> dict:
    totals = Counter()
    unknown = []
    for directory in sorted(root.glob("artifacts/*/teacher-*/compressed-*")):
        if not directory.is_dir():
            continue
        for requests in directory.rglob("requests.jsonl.gz"):
            parent = requests.parent
            provider = parent / "provider.jsonl.gz"
            with gzip.open(requests, "rt") as stream:
                n_requests = sum(1 for _ in stream)
            if provider.exists():
                with gzip.open(provider, "rt") as stream:
                    n_responses = sum(1 for _ in stream)
            else:
                n_responses = 0
            totals["requests"] += n_requests
            totals["responses"] += n_responses
            if n_responses != n_requests:
                unknown.append({"directory": str(parent), "requests": n_requests, "responses": n_responses})
            usage = parent / "usage.json"
            if usage.exists():
                summary = json.loads(usage.read_text())
                for call in summary.get("calls", []):
                    row = call["usage"]
                    totals["prompt_tokens"] += row["prompt_tokens"]
                    totals["completion_tokens"] += row["completion_tokens"]
                    totals["wall_s"] += call["wall_s"]
    return {**dict(totals), "unknown_requests": unknown, "inherited_judge_teacher_cost_excluded": True}


def fail_reasons(outcome: dict) -> list[str]:
    labels = []
    for attempt in outcome.get("attempts", []):
        if attempt.get("compression_preflight", {}).get("passed") is False:
            labels.append("preflight")
        for compression in attempt.get("compressions", []):
            if compression.get("budget", {}).get("passed") is False:
                labels.append("budget")
            error = str(compression.get("error") or "").lower()
            if not error:
                continue
            if "semantic" in error or "review" in error:
                labels.append("semantic_review")
            elif "source indices" in error or "coverage" in error or "retained" in error:
                labels.append("selection_or_coverage")
            elif "budget" in error or "exceeded" in error or "limit" in error:
                labels.append("budget")
            elif "verification" in error or "native" in error:
                labels.append("native_verification")
            elif "replay" in error or "tool" in error:
                labels.append("replay_or_tool")
            else:
                labels.append("other")
    return sorted(set(labels)) or ["other"]


def arm_report(name: str) -> dict:
    root = Path(RUN["arms"][name]["root"])
    results = {iid: json.loads((root / "artifacts" / iid / "result.json").read_text()) for iid in IDS}
    audit = json.loads((root / "sft-audit.json").read_text())
    audited = {json.loads(line)["instance_id"] for line in (root / "sft-audited.jsonl").read_text().splitlines()}
    producer = {iid for iid, row in results.items() if row["accepted"]}
    assert audit["completed"] == 20 and audit["accepted"] == len(audited)
    assert audited <= producer
    budget = []
    first = 0
    for iid in audited:
        outcome = results[iid]
        verified_originals = [a for a in outcome["attempts"] if a.get("verified")]
        if verified_originals and verified_originals[0].get("compressions"):
            if verified_originals[0]["compressions"][0].get("verified"):
                first += 1
        for attempt in outcome["attempts"]:
            for compression in attempt.get("compressions", []):
                if compression.get("verified") and compression.get("budget"):
                    budget.append(compression["budget"])
                    break
            else:
                continue
            break
    rejected = {iid: fail_reasons(row) for iid, row in results.items() if iid not in audited}
    return {
        "arm": name,
        "planned": 20,
        "completed": len(results),
        "producer_accepted": len(producer),
        "audit_accepted": len(audited),
        "first_compression_attempt_accepted": first,
        "accepted_ids": [iid for iid in IDS if iid in audited],
        "saved_parent_losses": [iid for iid in IDS if iid in LOSSES & audited],
        "lost_parent_controls": [iid for iid in IDS if iid in CONTROLS - audited],
        "additional_audit_rejections": audit["additional_audit_rejections"],
        "rejected_ids_and_reasons": rejected,
        "fresh_provider_usage": fresh_usage(root),
        "accepted_sequence_tokens_median": median([x["sequence_tokens"] for x in budget]) if budget else None,
        "accepted_virtual_l4_seconds_median": median([x["virtual_l4_s"] for x in budget]) if budget else None,
        "full_cohort_complete": audit["complete"],
    }


def main() -> None:
    reports = {arm: arm_report(arm) for arm in "ABCD"}
    control = set(reports["A"]["accepted_ids"])
    for arm, report in reports.items():
        accepted = set(report["accepted_ids"])
        report["gains_vs_A"] = [iid for iid in IDS if iid in accepted - control]
        report["losses_vs_A"] = [iid for iid in IDS if iid in control - accepted]
    output = {
        "schema": "compression20_matched_analysis_v1",
        "run_sha256": hashlib.sha256((EXP / "run.json").read_bytes()).hexdigest(),
        "source_tree_sha256": RUN["source_tree_sha256"],
        "planned_outcomes": 80,
        "completed_outcomes": sum(report["completed"] for report in reports.values()),
        "parent_audited_baseline_on_fixed20": 10,
        "no_manual_selection": True,
        "adaptive_search_not_full100_yield": True,
        "arms": reports,
    }
    (EXP / "analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: {m: v[m] for m in ("audit_accepted", "saved_parent_losses", "lost_parent_controls", "gains_vs_A", "losses_vs_A")} for k, v in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
