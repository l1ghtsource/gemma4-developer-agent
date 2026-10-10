import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import CollectionConfig, digest, json_digest, write_json

SOLVER_FIELDS = {
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "created_at",
    "hints_text",
}
BENCHMARK_OWNERS = {
    "django",
    "sympy",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas-dev",
    "matplotlib",
    "sphinx-doc",
    "pytest-dev",
    "astropy",
    "pydata",
    "pylint-dev",
    "psf",
    "fastapi",
    "textualize",
    "encode",
}


def select_tasks(
    rows: list[dict[str, Any]], families: dict[str, str], excluded: set[str], count: int, seed: str
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Select diverse owners deterministically without teacher or scorer outcomes."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected = []
    identities = set()
    for row in rows:
        iid, repo = row["instance_id"], row["repo"].lower()
        if iid in identities:
            raise ValueError("Duplicate source task identity: " + iid)
        identities.add(iid)
        owner = repo.split("/")[0]
        family = families[iid].lower()
        if repo in excluded or owner in excluded or family in excluded:
            rejected.append({"instance_id": iid, "reason": "evaluation_or_reserved_family"})
            continue
        if set(row) - SOLVER_FIELDS:
            raise ValueError("Solver input contains undeclared fields")
        grouped[family].append(row)
    selected = []
    ordered = sorted(grouped, key=lambda name: json_digest([seed, "family", name]))
    for family in ordered:
        grouped[family].sort(key=lambda row: json_digest([seed, row["instance_id"]]))
    while len(selected) < count and any(grouped.values()):
        for family in ordered:
            if grouped[family] and len(selected) < count:
                selected.append(grouped[family].pop(0))
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} eligible tasks remain; requested {count}")
    return selected, rejected


def prepare_cohort(
    release: Path,
    output: Path,
    config: CollectionConfig,
    exclusion_manifests: list[Path],
    policy: Path,
) -> dict[str, Any]:
    release = release.resolve()
    if output.exists():
        raise ValueError("Collection inputs are immutable; resume the existing campaign")
    source = json.loads((release / "manifest.json").read_text())
    if not source.get("ready_subset"):
        raise ValueError("A verified native task release is required")
    rows = [json.loads(line) for line in (release / "solver/tasks.jsonl").read_text().splitlines()]
    excluded = set(BENCHMARK_OWNERS)
    bindings = []
    for path in exclusion_manifests:
        manifest = json.loads(path.read_text())
        metadata = manifest.get("metadata", manifest.get("tasks"))
        if not isinstance(metadata, list) or not metadata:
            raise ValueError("Exclusion manifest has no task metadata")
        for task in metadata:
            repo = task["repo"].lower()
            excluded.update([repo, repo.split("/")[0]])
        bindings.append({"path": str(path.resolve()), "sha256": digest(path)})
    families, candidates = {}, {}
    for row in rows:
        iid = row["instance_id"]
        candidate = json.loads(
            (release / "evaluator/evidence" / iid / "candidate.json").read_text()
        )
        if candidate["pool"] != "external_dev":
            raise ValueError("Source contains a reserved task")
        families[iid] = candidate["family"]
        candidates[iid] = candidate
    selected, rejected = select_tasks(rows, families, excluded, config.tasks, config.seed)
    output.mkdir(parents=True)
    shutil.copytree(policy, output / "policy")
    (output / "solver/snapshots").mkdir(parents=True)
    (output / "evaluator/evidence").mkdir(parents=True)
    evaluator_rows = {
        row["instance_id"]: row
        for row in map(json.loads, (release / "evaluator/tasks.jsonl").read_text().splitlines())
    }
    bindings_by_task = {}
    for row in selected:
        iid = row["instance_id"]
        candidate = candidates[iid]
        snapshot = release / "solver/snapshots" / (iid + ".tgz")
        if digest(snapshot) != candidate["snapshot_sha256"]:
            raise ValueError("Snapshot binding changed: " + iid)
        evidence = release / "evaluator/evidence" / iid
        verification = json.loads((evidence / "verification.json").read_text())
        if verification["status"] != "accepted":
            raise ValueError("Task has no accepted independent environment evidence")
        pinned_snapshot = output / "solver/snapshots" / snapshot.name
        try:
            os.link(snapshot, pinned_snapshot)
        except OSError:
            shutil.copyfile(snapshot, pinned_snapshot)
        pinned_evidence = output / "evaluator/evidence" / iid
        shutil.copytree(evidence, pinned_evidence)
        bindings_by_task[iid] = {
            "snapshot": str(pinned_snapshot.resolve()),
            "snapshot_sha256": digest(snapshot),
            "evidence": str(pinned_evidence.resolve()),
            "verification_sha256": digest(evidence / "verification.json"),
            "evidence_hashes": {f.name: digest(f) for f in evidence.iterdir() if f.is_file()},
            "family": candidate["family"],
            "license": candidate["license_spdx"],
            "base_commit": candidate["base_commit"],
        }
    (output / "tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in selected))
    (output / "evaluator/tasks.jsonl").write_text(
        "".join(json.dumps(evaluator_rows[row["instance_id"]]) + "\n" for row in selected)
    )
    write_json(output / "config.json", config.model_dump())
    manifest = {
        "schema": "teacher_cohort_v1",
        "policy_hashes": {
            str(f.relative_to(output / "policy")): digest(f)
            for f in (output / "policy").rglob("*")
            if f.is_file()
        },
        "source_release": str(release),
        "source_manifest_sha256": digest(release / "manifest.json"),
        "source_solver_sha256": digest(release / "solver/tasks.jsonl"),
        "config_sha256": digest(output / "config.json"),
        "tasks_sha256": digest(output / "tasks.jsonl"),
        "n_tasks": len(selected),
        "evaluator_tasks_sha256": digest(output / "evaluator/tasks.jsonl"),
        "n_families": len({families[r["instance_id"]] for r in selected}),
        "selection": "Seeded owner-family round robin; no teacher outcome selection",
        "exclusions": sorted(excluded),
        "exclusion_manifests": bindings,
        "rejected": rejected,
        "bindings": bindings_by_task,
        "isolation_scope": "cv_v1/cv_v2 and conservative public SWE benchmark owner exclusions",
        "unknown_benchmark_or_teacher_pretraining_overlap": True,
        "solver_inputs": "Sanitized original issue and clean base only; no evaluator mounts",
    }
    write_json(output / "manifest.json", manifest)
    return manifest
