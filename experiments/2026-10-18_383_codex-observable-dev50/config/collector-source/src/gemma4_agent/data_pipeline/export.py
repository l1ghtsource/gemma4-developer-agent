import ast
import importlib
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.collection import freeze, load_candidates
from gemma4_agent.data_pipeline.dedup import excluded_duplicates
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Verification,
    sha256,
    write_json,
)
from gemma4_agent.data_pipeline.quality import Quarantine, historical_problem
from gemma4_agent.data_pipeline.verification import check_assets


def solver_record(candidate: Candidate) -> dict[str, Any]:
    return {
        "instance_id": candidate.task_id,
        "repo": candidate.repo,
        "base_commit": candidate.base_commit,
        "problem_statement": candidate.problem_statement,
        "created_at": candidate.created_at,
        "hints_text": "",
    }


def organizer_nodes(keys: list[str]) -> list[str]:
    # The official parser matches pytest classname::name; the raw strict IDs retain file as well.
    return ["::".join(key.split("::")[1:]) for key in keys]


def base_symbols(checkout: Path) -> list[dict[str, Any]]:
    symbols = []
    for path in sorted(checkout.rglob("*.py")):
        if ".git" in path.parts or path.is_symlink():
            continue
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.append(
                    {
                        "path": path.relative_to(checkout).as_posix(),
                        "name": node.name,
                        "line": node.lineno,
                        "kind": type(node).__name__,
                    }
                )
    return symbols


def snapshot_symbols(snapshot: Path) -> list[dict[str, Any]]:
    symbols = []
    with tarfile.open(snapshot) as archive:
        for member in sorted(archive.getmembers(), key=lambda item: item.name):
            path = Path(member.name)
            if (
                not member.isfile()
                or path.suffix != ".py"
                or path.is_absolute()
                or any(part in {"..", ".git"} for part in path.parts)
            ):
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            try:
                tree = ast.parse(source.read().decode("utf-8"))
            except (SyntaxError, UnicodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.append(
                        {
                            "path": path.as_posix(),
                            "name": node.name,
                            "line": node.lineno,
                            "kind": type(node).__name__,
                        }
                    )
    return symbols


def harbor_export(
    candidate: Candidate,
    record: Verification,
    source: Path,
    destination: Path,
    profile_args: list[str],
    prepare_commands: list[list[str]] | None = None,
) -> Path:
    upstream = importlib.import_module("repo2rlenv.emitter.harbor")
    image = json.loads((source / "build/image.json").read_text())["tag"]
    module = Path(__file__).with_name("harbor_verifier.py").read_text()
    labels = {
        "required_f2p": record.required_f2p,
        "required_p2p": record.required_p2p,
        "base_commit": candidate.base_commit,
        "pytest_args": profile_args,
    }
    if prepare_commands:
        labels["prepare_commands"] = prepare_commands
    task = upstream.HarborTask(
        name=candidate.task_id,
        org="gemma4-local",
        difficulty="unknown",
        description="Resolve the original GitHub issue",
        instruction=candidate.problem_statement,
        oracle_diff=(source / "patch.diff").read_text(),
        repo2env={
            "pipeline": "github_tasks_v1",
            "reward_kinds": ["test_execution"],
            "source_url": candidate.pr_url,
            "base_commit": candidate.base_commit,
            "execution_verifier": "junit_strict_v1",
            "license": candidate.license_spdx,
            "quality_review": "accepted",
            "reproducibility": {
                "mode": "local_only",
                "image_ref": image,
                "image_tag": image,
                "image_id": record.image_id,
                "image_visibility": "private",
                "platform": "linux/amd64",
            },
        },
        environment_dockerfile=(
            f"FROM --platform=linux/amd64 {image}\n"
            "COPY snapshot.tgz /tmp/snapshot.tgz\n"
            "RUN mkdir /workspace && tar -xzf /tmp/snapshot.tgz -C /workspace "
            "&& rm /tmp/snapshot.tgz\nWORKDIR /workspace\n"
            + "".join(f"RUN {json.dumps(command)}\n" for command in prepare_commands or [])
        ),
        test_script="#!/bin/sh\nset -eu\npython /tests/verifier.py\n",
        aux_files={
            "tests/verifier.py": module,
            "tests/labels.json": json.dumps(labels),
            "tests/test_patch.diff": (source / "test_patch.diff").read_text(),
        },
    )
    path = upstream.write_harbor_task(task, destination)
    shutil.copyfile(source / "snapshot.tgz", path / "environment/snapshot.tgz")
    return path


def export(config: PipelineConfig, root: Path) -> dict[str, Any]:
    config_hash = freeze(config, root)
    candidates = load_candidates(root)
    duplicates = excluded_duplicates(candidates, config.fuzzy_threshold)
    destination = root / "export"
    solver, evaluator = destination / "solver", destination / "evaluator"
    for directory in (solver / "snapshots", solver / "symbols", evaluator):
        directory.mkdir(parents=True, exist_ok=True)
    solver_rows, evaluator_rows, provenance = [], [], []
    quality_exclusions = {}
    for candidate in candidates:
        source = root / "candidates" / candidate.task_id
        verification = source / "verification.json"
        if not verification.exists() or candidate.task_id in duplicates:
            continue
        record = Verification.model_validate_json(verification.read_text())
        if record.status != "accepted":
            continue
        review_path = source / "quality-review.json"
        if not review_path.exists():
            quality_exclusions[candidate.task_id] = "quality_review_pending"
            continue
        review = json.loads(review_path.read_text())
        if review["candidate_sha256"] != sha256(candidate.model_dump_json()) or review[
            "verification_sha256"
        ] != sha256(verification.read_bytes()):
            raise ValueError("Quality review inputs changed")
        if review["decision"] != "accepted":
            quality_exclusions[candidate.task_id] = review["note"]
            continue
        try:
            problem = historical_problem(
                json.loads((source / "issue_sources.json").read_text()),
                candidate.first_fix_at,
                config.min_problem_chars,
            )
            if problem != candidate.problem_statement:
                raise ValueError("Issue provenance differs from candidate problem")
        except Quarantine as error:
            quality_exclusions[candidate.task_id] = str(error)
            continue
        if candidate.pool != "external_dev":
            raise ValueError("Held-out tasks cannot be exported to development/training")
        check_assets(candidate, source)
        if (
            record.candidate_sha256 != sha256(candidate.model_dump_json())
            or record.config_sha256 != config_hash
        ):
            raise ValueError("Export candidate does not match verification")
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
        shutil.copyfile(source / "snapshot.tgz", solver / "snapshots" / f"{candidate.task_id}.tgz")
        write_json(
            solver / "symbols" / f"{candidate.task_id}.json",
            snapshot_symbols(source / "snapshot.tgz"),
        )
        profile = next(p for p in config.repositories if p.repo == candidate.repo)
        harbor_export(
            candidate,
            record,
            source,
            destination / "harbor",
            profile.pytest_args,
            profile.prepare_commands,
        )
        provenance.append(
            {
                "task_id": candidate.task_id,
                "repo": candidate.repo,
                "family": candidate.family,
                "pool": candidate.pool,
                "domain": candidate.domain,
                "license_spdx": candidate.license_spdx,
                "license_at_base_sha256": candidate.license_at_base_sha256,
                "snapshot_sha256": candidate.snapshot_sha256,
                "verification_sha256": sha256(verification.read_bytes()),
                "image_id": record.image_id,
                "quality_review": review["decision"],
                "competition_compatibility": "not_yet_official_harness_audited",
            }
        )
    for directory, rows in ((solver, solver_rows), (evaluator, evaluator_rows)):
        (directory / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    accepted_ids = {row["task_id"] for row in provenance}
    for task_dir in (destination / "harbor").glob("*"):
        if (
            task_dir.is_dir()
            and task_dir.name not in accepted_ids
            and (task_dir / "task.toml").exists()
        ):
            shutil.rmtree(task_dir)
    for directory in (solver / "snapshots", solver / "symbols"):
        for path in directory.iterdir():
            if path.stem not in accepted_ids:
                path.unlink()
    manifest = {
        "schema": "organizer_task_fields_v1",
        "config_sha256": config_hash,
        "tasks": provenance,
        "accepted_count": len(provenance),
        "quality_exclusions": quality_exclusions,
        "retrieval": "base_only_ast_symbols; no complete call graph or embeddings",
        "held_out_pools_opened": False,
        "training_gate": "A+B freeze and quality review required",
    }
    write_json(destination / "manifest.json", manifest)
    return manifest
