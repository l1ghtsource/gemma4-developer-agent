import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.collection import freeze
from gemma4_agent.data_pipeline.dedup import excluded_duplicates
from gemma4_agent.data_pipeline.models import Candidate, PipelineConfig, sha256, write_json
from gemma4_agent.data_pipeline.verification import check_assets


def development_candidates(source: Path) -> list[Candidate]:
    config = PipelineConfig.model_validate_json((source / "config.json").read_text())
    allowed = {p.repo for p in config.repositories if p.pool == "external_dev"}
    prefixes = tuple(repo.replace("/", "__") + "-" for repo in allowed)
    result = []
    for path in sorted((source / "candidates").glob("*/candidate.json")):
        if not path.parent.name.startswith(prefixes):
            raise ValueError("Candidate path is outside the development whitelist")
        candidate = Candidate.model_validate_json(path.read_text())
        if candidate.repo not in allowed or candidate.pool != "external_dev":
            raise ValueError("Candidate metadata is outside the development whitelist")
        result.append(candidate)
    return result


def deduplicate(source: Path, output: Path) -> dict[str, Any]:
    config = PipelineConfig.model_validate_json((source / "config.json").read_text())
    candidates = development_candidates(source)
    inputs = {
        "config_sha256": sha256((source / "config.json").read_bytes()),
        "threshold": config.fuzzy_threshold,
        "candidate_hashes": {c.task_id: sha256(c.model_dump_json()) for c in candidates},
    }
    checkpoint = output / "dedup-inputs.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()) != inputs:
        raise ValueError("Deduplication inputs changed; use a new output directory")
    write_json(checkpoint, inputs)
    started = time.monotonic()
    exclusions = excluded_duplicates(candidates, config.fuzzy_threshold)
    write_json(output / "duplicate-exclusions.json", exclusions)
    report = {
        "normalized": len(candidates),
        "duplicate_excluded": len(exclusions),
        "unique_candidates": len(candidates) - len(exclusions),
        "reasons": dict(Counter(exclusions.values())),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "inputs_sha256": sha256(checkpoint.read_bytes()),
        "semantic_code_and_benchmark_audit": "pending",
        "training_eligible": False,
    }
    write_json(output / "dedup-report.json", report)
    return report


def prepare_verification(
    source: Path, output: Path, config: PipelineConfig, dedup_output: Path
) -> dict[str, Any]:
    inputs = json.loads((dedup_output / "dedup-inputs.json").read_text())
    exclusions = json.loads((dedup_output / "duplicate-exclusions.json").read_text())
    profiles = {p.repo: p for p in config.repositories}
    if any(p.pool != "external_dev" for p in profiles.values()):
        raise ValueError("Verification profiles must only contain development repositories")
    candidates = [
        c
        for c in development_candidates(source)
        if c.repo in profiles and c.task_id not in exclusions
    ]
    for candidate in candidates:
        profile = profiles[candidate.repo]
        if candidate.pool != profile.pool or candidate.family != profile.family:
            raise ValueError("Verification profile changed candidate pool or family")
        if inputs["candidate_hashes"].get(candidate.task_id) != sha256(candidate.model_dump_json()):
            raise ValueError("Candidate changed after corpus deduplication")
        check_assets(candidate, source / "candidates" / candidate.task_id)
    freeze(config, output)
    for candidate in candidates:
        origin = source / "candidates" / candidate.task_id
        destination = output / "candidates" / candidate.task_id
        destination.mkdir(parents=True, exist_ok=True)
        for name in (
            "candidate.json",
            "patch.diff",
            "test_patch.diff",
            "snapshot.tgz",
            "issue_sources.json",
        ):
            src, dst = origin / name, destination / name
            if dst.exists():
                if sha256(src.read_bytes()) != sha256(dst.read_bytes()):
                    raise ValueError("Prepared verification asset changed")
                continue
            if name == "snapshot.tgz":
                os.link(src, dst)
            else:
                shutil.copyfile(src, dst)
    report = {
        "prepared": len(candidates),
        "by_repo": dict(Counter(c.repo for c in candidates)),
        "source": str(source),
        "dedup_inputs_sha256": sha256((dedup_output / "dedup-inputs.json").read_bytes()),
        "exclusions_sha256": sha256((dedup_output / "duplicate-exclusions.json").read_bytes()),
        "config_sha256": sha256((output / "config.json").read_bytes()),
        "candidate_hashes": {c.task_id: sha256(c.model_dump_json()) for c in candidates},
        "training_eligible": False,
    }
    path = output / "source-manifest.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("Prepared source manifest changed")
    write_json(path, report)
    return report
