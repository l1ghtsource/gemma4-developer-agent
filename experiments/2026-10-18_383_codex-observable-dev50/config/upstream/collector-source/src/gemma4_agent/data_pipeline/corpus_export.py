import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.export import organizer_nodes, solver_record
from gemma4_agent.data_pipeline.junit import acceptance
from gemma4_agent.data_pipeline.mass_verification import VerificationQueue
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Verification,
    sha256,
    write_json,
)
from gemma4_agent.data_pipeline.quality import historical_problem
from gemma4_agent.data_pipeline.verification import check_assets


def bound_review(
    source: Path, roots: list[Path], candidate: Candidate, verification: Path
) -> dict[str, Any] | None:
    locations = [
        source / "quality-review.json",
        *(root / "candidates" / candidate.task_id / "quality-review.json" for root in roots),
    ]
    matching = []
    for path in locations:
        if not path.exists():
            continue
        review = json.loads(path.read_text())
        if review.get("candidate_sha256") == sha256(candidate.model_dump_json()) and review.get(
            "verification_sha256"
        ) == sha256(verification.read_bytes()):
            matching.append(review)
    if matching and any(review != matching[0] for review in matching[1:]):
        raise ValueError("Conflicting quality reviews for " + candidate.task_id)
    return matching[0] if matching else None


def export_corpus(
    run: Path, destination: Path, *, review_roots: list[Path], allow_partial: bool = False
) -> dict[str, Any]:
    queue = VerificationQueue(run / "queue.sqlite3")
    rows = queue.rows()
    report = queue.report()
    if not allow_partial and not report["complete_execution"]:
        raise ValueError(
            "Final dataset requires all candidates resolved; pending work or environment blockers remain"
        )
    if destination.exists():
        raise ValueError("Dataset destination already exists; releases are immutable")
    selected = []
    outcomes = []
    for row in rows:
        outcome = dict(row)
        if row["state"] != "native_accepted":
            outcomes.append(outcome)
            continue
        verification = Path(row["result_path"])
        source = verification.parent
        candidate = Candidate.model_validate_json((source / "candidate.json").read_text())
        record = Verification.model_validate_json(verification.read_text())
        if (
            candidate.task_id != row["task_id"]
            or candidate.pool != "external_dev"
            or sha256(candidate.model_dump_json()) != row["candidate_hash"]
            or record.candidate_sha256 != row["candidate_hash"]
            or record.status != "accepted"
        ):
            raise ValueError("Queue and verification inputs differ")
        reasons, f2p, p2p = acceptance(record.stages, 2)
        if reasons or f2p != record.required_f2p or p2p != record.required_p2p:
            raise ValueError("Native acceptance has incomplete or changed test evidence")
        review = bound_review(source, review_roots, candidate, verification)
        outcome["quality_review"] = review["decision"] if review else "not_required"
        outcomes.append(outcome)
        if review is None or review["decision"] == "accepted":
            config_path = source.parent.parent / "config.json"
            config = PipelineConfig.model_validate_json(config_path.read_text())
            if record.config_sha256 != sha256(config_path.read_bytes()):
                raise ValueError("Verification configuration changed")
            problem = historical_problem(
                json.loads((source / "issue_sources.json").read_text()),
                candidate.first_fix_at,
                config.min_problem_chars,
            )
            if problem != candidate.problem_statement:
                raise ValueError("Original issue provenance changed")
            check_assets(candidate, source)
            selected.append((source, candidate, record, review, config_path))
    staging = destination.with_name(destination.name + ".partial")
    if staging.exists():
        raise ValueError("Incomplete export already exists; inspect it before retrying")
    staging.mkdir(parents=True)
    solver, evaluator = staging / "solver", staging / "evaluator"
    (solver / "snapshots").mkdir(parents=True)
    evaluator.mkdir()
    solver_rows, evaluator_rows, provenance = [], [], []
    for source, candidate, record, review, config_path in selected:
        row = solver_record(candidate)
        solver_rows.append(row)
        evaluator_rows.append(
            {
                **row,
                "patch": (source / "patch.diff").read_text(),
                "test_patch": (source / "test_patch.diff").read_text(),
                "FAIL_TO_PASS": organizer_nodes(record.required_f2p),
                "PASS_TO_PASS": organizer_nodes(record.required_p2p),
                "environment_setup_commit": candidate.base_commit,
            }
        )
        snapshot = solver / "snapshots" / (candidate.task_id + ".tgz")
        try:
            os.link(source / "snapshot.tgz", snapshot)
        except OSError:
            shutil.copyfile(source / "snapshot.tgz", snapshot)
        evidence = evaluator / "evidence" / candidate.task_id
        evidence.mkdir(parents=True)
        shutil.copyfile(config_path, evidence / "config.json")
        for name in ["candidate.json", "verification.json", "issue_sources.json"]:
            shutil.copyfile(source / name, evidence / name)
        if review is not None:
            write_json(evidence / "quality-review.json", review)
        write_json(
            evidence / "export-checks.json",
            {
                "policy": "execution_and_provenance_v1",
                "manual_review_required": False,
                "verification_sha256": sha256((source / "verification.json").read_bytes()),
                "candidate_sha256": sha256(candidate.model_dump_json()),
                "checks": [
                    "stable_test_transitions",
                    "frozen_environment",
                    "historical_issue_provenance",
                    "source_asset_hashes",
                ],
            },
        )
        archive = source.parent.parent / "image-archive.json"
        if archive.exists():
            shutil.copyfile(archive, evidence / "image-archive.json")
        provenance.append(
            {
                "task_id": candidate.task_id,
                "license_spdx": candidate.license_spdx,
                "license_at_base_sha256": candidate.license_at_base_sha256,
                "snapshot_sha256": candidate.snapshot_sha256,
                "image_id": record.image_id,
                "verification_sha256": sha256((source / "verification.json").read_bytes()),
                "competition_compatibility": "not_yet_official_harness_audited",
            }
        )
    for root, items in [(solver, solver_rows), (evaluator, evaluator_rows)]:
        (root / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    write_json(evaluator / "all-outcomes.json", outcomes)
    files = {}
    for path in sorted(staging.rglob("*")):
        if path.is_file():
            with path.open("rb") as file:
                files[path.relative_to(staging).as_posix()] = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()
    manifest = {
        "schema": "organizer_task_fields_v1",
        "is_final": report["complete_execution"],
        "ready_subset": True,
        "total_candidates": len(rows),
        "accepted_count": len(selected),
        "states": report["states"],
        "manual_review_required": False,
        "known_quality_excluded": [
            row["task_id"] for row in outcomes if row.get("quality_review") == "quarantine"
        ],
        "tasks": provenance,
        "files": files,
        "training_eligible": False,
        "benchmark_overlap_audit": "pending",
        "source_run": str(run),
    }
    write_json(staging / "manifest.json", manifest)
    staging.rename(destination)
    return manifest
