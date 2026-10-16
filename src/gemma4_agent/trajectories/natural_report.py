import json
from collections import Counter
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.audit import usage_cost
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.natural_factory import audit_natural_record
from gemma4_agent.trajectories.pipeline import validate_inputs

NATURAL_STAGES = (
    "generation",
    "source_lineage",
    "retained_reasoning",
    "source_actions",
    "source_native",
    "replay",
    "trace_quality",
    "factual_quality",
    "replay_native",
    "student_encoding",
    "preparation_provenance",
    "independent_audit",
)


def natural_stage_funnel(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count attempts and distinct tasks separately, preserving unknown legacy metadata."""
    attempts: Counter[str] = Counter()
    tasks: Counter[str] = Counter()
    unknown = 0
    for row in rows:
        reached = set()
        for attempt in row.get("public_attempts", []):
            stages = attempt.get("completed_stages")
            if stages is None:
                unknown += 1
                continue
            if not isinstance(stages, list) or any(stage not in NATURAL_STAGES for stage in stages):
                raise ValueError("Unknown natural collection stage")
            positions = [NATURAL_STAGES.index(stage) for stage in stages]
            if positions != sorted(set(positions)):
                raise ValueError("Natural collection stages repeat or change order")
            attempts.update(stages)
            reached.update(stages)
        tasks.update(reached)
    return {
        "attempts_without_stage_metadata": unknown,
        "stages": {
            stage: {"attempts": attempts[stage], "tasks": tasks[stage]} for stage in NATURAL_STAGES
        },
        "scope": "Recorded completed stages, not independent evidence or an acceptance rule. Missing legacy stage metadata stays unknown.",
    }


def natural_provider_cost(output: Path) -> dict[str, Any]:
    """Distinguish a costed local rejection from an unfinished model request."""
    cost = usage_cost(output)
    uncertain, local = [], []
    for row in cost["interrupted_calls_possible"]:
        solve = json.loads((output / row["stage"] / "solve.json").read_text())
        provider = solve.get("provider", {})
        if (
            provider.get("usage_complete")
            and provider.get("n_requests") == provider.get("n_calls")
            and provider.get("unfinished_requests") == 0
        ):
            local.append({"stage": row["stage"], "error": row["error"]})
        else:
            uncertain.append(row)
    cost.update(
        interrupted_calls_possible=uncertain,
        costed_local_rejections=local,
        complete_cost=cost["calls_with_usage"] == cost["observed_calls"]
        and not uncertain
        and not cost["unfinished_requests"],
    )
    return cost


def natural_checkpoints(
    output: Path, ids: list[str], *, diagnostic_only: bool
) -> list[dict[str, Any]]:
    """Keep every registered identity and prevent exporting another run's records."""
    if len(set(ids)) != len(ids):
        raise ValueError("Natural cohort contains duplicate IDs")
    rows = []
    for iid in ids:
        directory = output / "artifacts" / iid
        checkpoint = directory / "result.json"
        if not checkpoint.exists():
            rows.append({"instance_id": iid, "observed": False, "accepted": False})
            continue
        result = json.loads(checkpoint.read_text())
        if result["instance_id"] != iid or result["diagnostic_only"] != diagnostic_only:
            raise ValueError("Natural checkpoint identity or diagnostic scope changed")
        if result["accepted"]:
            attempt = next((r for r in result["public_attempts"] if r["accepted"]), None)
            if attempt is None or not result.get("final_independent_audit"):
                raise ValueError("Natural acceptance has no completed audited attempt")
            expected = directory / f"public-{attempt['attempt']}" / "sft.json"
            if Path(result["sft"]).resolve() != expected.resolve():
                raise ValueError("Natural SFT path is outside its registered attempt")
            sft = json.loads(expected.read_text())
            if sft["instance_id"] != iid or sft["diagnostic_only"] != diagnostic_only:
                raise ValueError("Natural export identity or diagnostic scope changed")
        rows.append({**result, "observed": True})
    return rows


def finalize_natural(
    root: Path,
    output: Path,
    policies: Path,
    destination: Path,
    *,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Audit all accepted records independently and retain failures, costs and denominators."""
    registration = json.loads((output / "registration.json").read_text())
    for name, expected in registration["source_hashes"].items():
        if digest(Path(name)) != expected:
            raise ValueError("Natural finalizer found changed registered source: " + name)
    _, manifest = validate_inputs(root)
    if digest(root / "manifest.json") != registration["parent_manifest_sha256"]:
        raise ValueError("Natural finalizer found a different parent cohort")
    diagnostic = registration["diagnostic_only"]
    if not diagnostic and registration.get("diagnostic_experts"):
        raise ValueError("Research collection cannot reuse diagnostic expert outcomes")
    settings = NaturalSettings.model_validate(registration["settings"])
    tasks = {
        t["instance_id"]: t
        for t in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    ids = registration["ids"]
    if any(iid not in tasks or iid not in manifest["bindings"] for iid in ids):
        raise ValueError("Natural cohort contains an unbound task")
    rows = natural_checkpoints(output, ids, diagnostic_only=diagnostic)
    complete = all(row["observed"] for row in rows)
    if require_complete and not complete:
        raise ValueError("Natural final audit requires all registered outcomes")
    destination.mkdir(parents=True, exist_ok=False)
    accepted, rejected = [], []
    for row in rows:
        if not row["accepted"]:
            continue
        directory = Path(row["sft"]).parent
        try:
            audit_natural_record(
                root,
                tasks[row["instance_id"]],
                settings,
                directory,
                policies,
                destination=destination / "records" / (row["instance_id"] + ".json"),
            )
            accepted.append(json.loads((directory / "sft.json").read_text()))
        except Exception as exc:
            rejected.append(
                {"instance_id": row["instance_id"], "error": f"{type(exc).__name__}: {exc}"}
            )
    export = destination / ("diagnostic-sft-audited.jsonl" if diagnostic else "sft-audited.jsonl")
    export.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted))
    write_json(destination / "outcomes.json", rows)
    attempts = [a for r in rows for a in r.get("public_attempts", [])]
    accepted_ids = {r["instance_id"] for r in accepted}
    funnel: Counter[str] = Counter()
    for row in rows:
        if not row["observed"]:
            funnel["pending"] += 1
        elif not row.get("eligible"):
            judgment = output / "artifacts" / row["instance_id"] / "judging/result.json"
            details = json.loads(judgment.read_text()) if judgment.exists() else {}
            category = details.get("exclusion_category")
            if category in {"solution_disclosed", "unsupported_patch"}:
                funnel["excluded_" + category] += 1
            else:
                funnel["operational_or_unclassified_eligibility_failure"] += 1
        elif not row.get("expert_verified"):
            funnel["expert_failure"] += 1
        elif row["instance_id"] in accepted_ids:
            funnel["accepted"] += 1
        elif row["accepted"]:
            funnel["additional_independent_audit_rejection"] += 1
        else:
            funnel["public_rollout_replay_or_quality_failure"] += 1
    report = {
        "schema": "natural_online_reasoning_report_v1",
        "complete": complete,
        "diagnostic_only": diagnostic,
        "planned": len(ids),
        "completed": sum(r["observed"] for r in rows),
        "eligible": sum(bool(r.get("eligible")) for r in rows),
        "expert_verified": sum(bool(r.get("expert_verified")) for r in rows),
        "fresh_expert_attempts": sum(len(r.get("expert_attempts", [])) for r in rows),
        "expert_first_attempt": sum(
            bool(r.get("expert_attempts") and r["expert_attempts"][0]["verified"]) for r in rows
        ),
        "expert_any_attempt": sum(
            any(a["verified"] for a in r.get("expert_attempts", [])) for r in rows
        ),
        "public_attempts": len(attempts),
        "public_native_first_attempt": sum(
            bool(r.get("public_attempts") and r["public_attempts"][0].get("public_native_passed"))
            for r in rows
        ),
        "public_native_any_attempt": sum(
            any(a.get("public_native_passed") for a in r.get("public_attempts", [])) for r in rows
        ),
        "producer_accepted": sum(r["accepted"] for r in rows),
        "audited_accepted": len(accepted),
        "additional_rejections": rejected,
        "yield_all_planned": len(accepted) / len(ids) if ids else 0,
        "funnel": dict(funnel),
        "collection_stages": natural_stage_funnel(rows),
        "teaching_mode": settings.teaching_mode,
        "thought_retention": settings.thought_retention,
        "native_preparation_profile": settings.native_preparation_profile,
        "sft_sha256": digest(export),
        "source_registration_sha256": digest(output / "registration.json"),
        "fresh_provider_cost": natural_provider_cost(output),
        "copied_experts": registration.get("copied_expert_hashes", {}),
        "scope": (
            "Diagnostic capability only; copied expert costs/outcomes are separate and no record is training data."
            if diagnostic
            else "Fresh private expert followed by the declared compact teaching variant. Retries are not pass@1. No Gemma benefit or real L4 qualification is established."
        ),
    }
    write_json(destination / "report.json", report)
    return report
