import json
import os
import shutil
from collections import defaultdict
from copy import deepcopy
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


def validate_policy(config: CollectionConfig, policy: Path) -> None:
    if config.eligibility_citations == "line_ranges" and config.version != "teacher_factory_v6":
        raise ValueError("Indexed eligibility evidence requires the automatic version6 factory")
    if config.version == "teacher_factory_v6":
        if config.mode != "reference_rollout" or config.rationale_mode != "actions_only":
            raise ValueError("Version6 requires reference rollout with actions-only targets")
    elif config.rationale_mode == "actions_only":
        raise ValueError("Actions-only targets require the separately registered version6")
    if config.rationale_mode == "prefix_only" and (
        config.mode != "reference_rollout" or config.version != "teacher_factory_v5"
    ):
        raise ValueError("Prefix-only annotation requires version5 reference rollout")
    if config.mode != "reference_rollout":
        return
    for path in (
        "judging/alignment.md",
        "teaching/reference_rollout.md",
        "compression/evidence.md",
        "compression/review.md",
        "compression/causal.md",
    ):
        if not (policy / path).is_file():
            raise ValueError("Three-stage collection requires a frozen policy: " + path)
    if (
        config.version not in {"teacher_factory_v4", "teacher_factory_v5", "teacher_factory_v6"}
        or not config.teacher_tokenizer
    ):
        raise ValueError("Three-stage collection requires version4/5/6 and exact teacher tokenizer")
    if config.version == "teacher_factory_v5":
        if config.rationale_mode != "prefix_only":
            raise ValueError("Version5 requires prefix-only annotation")
        if not (policy / "compression/rationale.md").is_file():
            raise ValueError("Prefix-only annotation requires a frozen rationale policy")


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
    validate_policy(config, policy)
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


def revise_cohort(
    parent: Path, output: Path, config: CollectionConfig, policy: Path
) -> dict[str, Any]:
    """Freeze new execution settings with exactly the parent's tasks and environments."""
    from gemma4_agent.trajectories.pipeline import validate_inputs

    parent, output = parent.resolve(), output.resolve()
    validate_policy(config, policy)
    previous, manifest = validate_inputs(parent)
    if output.exists():
        raise ValueError("A revised collection must use a new immutable output directory")
    if config.tasks != previous.tasks or config.seed != previous.seed:
        raise ValueError("A revision must retain the fixed task count and selection seed")
    output.mkdir(parents=True)
    shutil.copytree(policy, output / "policy")
    shutil.copyfile(parent / "tasks.jsonl", output / "tasks.jsonl")
    (output / "evaluator").mkdir()
    shutil.copyfile(parent / "evaluator/tasks.jsonl", output / "evaluator/tasks.jsonl")
    revised = deepcopy(manifest)
    for binding in revised["bindings"].values():
        snapshot = Path(binding["snapshot"])
        if digest(snapshot) != binding["snapshot_sha256"]:
            raise ValueError("Parent snapshot changed")
        target = output / "solver/snapshots" / snapshot.name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(snapshot, target)
        except OSError:
            shutil.copyfile(snapshot, target)
        evidence = Path(binding["evidence"])
        for name, expected in binding["evidence_hashes"].items():
            if digest(evidence / name) != expected:
                raise ValueError("Parent environment evidence changed: " + name)
        pinned_evidence = output / "evaluator/evidence" / evidence.name
        shutil.copytree(evidence, pinned_evidence)
        archive = json.loads((pinned_evidence / "image-archive.json").read_text())
        original_archive = Path(archive["path"])
        backup = parent / "evaluator/image-archives" / original_archive.name
        source_archive = backup if backup.exists() else original_archive
        if digest(source_archive) != archive["sha256"]:
            raise ValueError("Parent environment archive changed")
        target_archive = output / "evaluator/image-archives" / original_archive.name
        target_archive.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source_archive, target_archive)
        except OSError:
            shutil.copyfile(source_archive, target_archive)
        archive["path"] = str(target_archive)
        write_json(pinned_evidence / "image-archive.json", archive)
        binding.update(
            snapshot=str(target),
            evidence=str(pinned_evidence),
            evidence_hashes={
                file.name: digest(file) for file in pinned_evidence.iterdir() if file.is_file()
            },
        )
    write_json(output / "config.json", config.model_dump())
    revised.update(
        parent_cohort=str(parent),
        parent_manifest_sha256=digest(parent / "manifest.json"),
        config_sha256=digest(output / "config.json"),
        policy_hashes={
            str(file.relative_to(output / "policy")): digest(file)
            for file in (output / "policy").rglob("*")
            if file.is_file()
        },
    )
    if digest(output / "tasks.jsonl") != manifest["tasks_sha256"]:
        raise ValueError("A revision changed the fixed tasks")
    write_json(output / "manifest.json", revised)
    return revised


def copy_frozen_originals(parent: Path, output: Path) -> dict[str, Any]:
    """Pin prior judgments and actual teacher executions for a compression-only study."""
    if (output / "reused-inputs.json").exists():
        raise ValueError("Frozen original inputs are already registered")
    source = json.loads((parent / "status.json").read_text())
    ids = [
        json.loads(line)["instance_id"]
        for line in (parent / "tasks.jsonl").read_text().splitlines()
    ]
    if source["planned"] != len(ids) or source["completed"] != len(ids):
        raise ValueError("Every parent task must have a terminal outcome before reuse")
    hashes: dict[str, str] = {}
    for iid in ids:
        original = parent / "artifacts" / iid
        if not (original / "result.json").is_file():
            raise ValueError("Parent task lacks terminal evidence: " + iid)
        destination = output / "artifacts" / iid
        destination.mkdir(parents=True)
        if not (original / "judging/result.json").is_file():
            raise ValueError("Parent task lacks frozen judgment: " + iid)
        shutil.copytree(original / "judging", destination / "judging")
        for directory in sorted(original.glob("teacher-[0-9]*")):
            if not directory.is_dir():
                continue
            shutil.copytree(
                directory,
                destination / directory.name,
                ignore=shutil.ignore_patterns("compressed-*", "compression-preflight.json"),
            )
        for file in destination.rglob("*"):
            if file.is_file():
                hashes[str(file.relative_to(output))] = digest(file)
    registry = {
        "schema": "frozen_teacher_reuse_v1",
        "parent": str(parent),
        "parent_manifest_sha256": digest(parent / "manifest.json"),
        "parent_status_sha256": digest(parent / "status.json"),
        "task_ids": ids,
        "judging_and_originals_only": True,
        "input_hashes": dict(sorted(hashes.items())),
    }
    write_json(output / "reused-inputs.json", registry)
    return registry


def prepare_reused_originals(
    parent: Path, output: Path, config: CollectionConfig, policy: Path
) -> dict[str, Any]:
    """Register unchanged tasks and actual originals under new compression policies."""
    if not config.frozen_teacher_reuse or config.version != "teacher_factory_v6":
        raise ValueError("Original reuse requires the declared automatic version6 mode")
    parent, output = parent.resolve(), output.resolve()
    manifest = revise_cohort(parent, output, config, policy)
    registry = copy_frozen_originals(parent, output)
    manifest["reused_inputs_sha256"] = digest(output / "reused-inputs.json")
    manifest["reused_original_count"] = len(registry["task_ids"])
    write_json(output / "manifest.json", manifest)
    return manifest
