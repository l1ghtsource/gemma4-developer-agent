import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from scripts import ROOT
from scripts.runtime.runtime_tools import (
    HEALTH_IMAGE,
    IMAGE,
    checked_output,
    pinned_httpbin_wheel,
    sha256,
    verify_manifest,
    verify_py312_companions,
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def command_record(result: Any) -> dict[str, Any]:
    """Record the official ExecutionResult dataclass without changing its return value."""
    return {
        name: getattr(result, name)
        for name in ("exit_code", "stdout", "stderr", "status", "duration_seconds")
    }


def development_ids(protocol: str, requested: list[str], root: Path = ROOT) -> list[str]:
    """Reject held-out tasks and changed frozen inputs before loading any task labels."""
    split = root / "experiments/_splits/cv_v1"
    manifest = json.loads((split / "manifest.json").read_text())
    if sha256(root / "data/tasks.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Task dataset differs from the frozen cv_v1 dataset")
    pools = {}
    for pool in ("dev", "smoke"):
        path = split / f"{pool}_ids.txt"
        if sha256(path) != manifest["files_sha256"][path.name]:
            raise ValueError(f"Frozen IDs changed: {path.name}")
        pools[pool] = path.read_text().splitlines()
    if protocol not in pools:
        raise ValueError("Gold-health feedback is restricted to dev or smoke")
    ids = requested or pools[protocol]
    if len(ids) != len(set(ids)) or not set(ids) <= set(pools[protocol]):
        raise ValueError("Requested tasks are duplicated or outside the frozen development pool")
    return ids


def health_ids(
    protocol: str,
    requested: list[str],
    root: Path = ROOT,
    *,
    allow_heldout_health: bool = False,
) -> list[str]:
    if protocol != "gold_all":
        return development_ids(protocol, requested, root)
    if not allow_heldout_health:
        raise ValueError("All-task health requires explicit held-out environment authorization")
    development_ids("dev", [], root)
    split = root / "experiments/_splits/cv_v1"
    manifest = json.loads((split / "manifest.json").read_text())
    ids = []
    for pool in ("dev", "selection", "final_holdout"):
        path = split / f"{pool}_ids.txt"
        if sha256(path) != manifest["files_sha256"][path.name]:
            raise ValueError(f"Frozen IDs changed: {path.name}")
        ids.extend(path.read_text().splitlines())
    if len(set(ids)) != len(ids) or (requested and set(requested) != set(ids)):
        raise ValueError("All-task health must cover the complete disjoint frozen dataset")
    return sorted(ids)


def junit_counts(path: Path) -> dict[str, Any]:
    """Count actual testcases, retaining collection errors and skips as non-passes."""
    if not path.is_file():
        return {"valid": False, "tests": 0, "passed": 0, "failures": 0, "errors": 0, "skipped": 0}
    try:
        root = ET.fromstring(path.read_text())
    except ET.ParseError:
        return {"valid": False, "tests": 0, "passed": 0, "failures": 0, "errors": 0, "skipped": 0}
    cases = list(root.iter("testcase"))
    counts = dict.fromkeys(("passed", "failures", "errors", "skipped"), 0)
    for case in cases:
        key = next(
            (
                key
                for tag, key in (
                    ("failure", "failures"),
                    ("error", "errors"),
                    ("skipped", "skipped"),
                )
                if case.find(tag) is not None
            ),
            "passed",
        )
        counts[key] += 1
    return {"valid": bool(cases), "tests": len(cases), **counts}


def health_outcome(base: dict[str, Any], gold: dict[str, Any]) -> tuple[bool, str]:
    if not gold.get("resolved"):
        return False, "gold_failed"
    if not gold["junit"]["valid"] or gold["junit"]["passed"] == 0:
        return False, "gold_missing_test_evidence"
    if base.get("resolved"):
        return False, "base_already_passes"
    if not base["junit"]["valid"] or base["junit"]["errors"]:
        return False, "base_environment_or_collection_error"
    if base["junit"]["failures"] == 0:
        return False, "base_no_functional_failure"
    return True, "functional_fail_to_pass"


def register(args: argparse.Namespace, ids: list[str]) -> Path:
    now = datetime.now(UTC)
    exp_id = args.exp_id or f"{now:%Y-%m-%d}_001_gold-health-{now:%H%M%S}"
    if Path(exp_id).name != exp_id or not exp_id.startswith(f"{now:%Y-%m-%d}_"):
        raise ValueError("exp_id must be a single directory name with today's UTC date prefix")
    verify_manifest(ROOT / "third_party/wheelhouse")
    if args.image == HEALTH_IMAGE:
        verify_py312_companions()
    image_digest = checked_output("docker", "image", "inspect", args.image, "--format", "{{.Id}}")
    profile_manifest = None
    if args.wheel_profiles:
        profile_manifest = json.loads((args.wheel_profiles / "manifest.json").read_text())
        if profile_manifest["dataset_sha256"] != sha256(ROOT / "data/tasks.jsonl"):
            raise ValueError("Wheel profile dataset differs from cv_v1")
        seen = {}
        for iid in ids:
            if {p.name for p in (args.wheel_profiles / iid).glob("*.whl")} != set(
                profile_manifest["tasks"][iid]["wheel_hashes"]
            ):
                raise ValueError(f"Wheel profile differs from frozen file set: {iid}")
            for name, expected in profile_manifest["tasks"][iid]["wheel_hashes"].items():
                path = args.wheel_profiles / iid / name
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if key not in seen:
                    seen[key] = sha256(path)
                if seen[key] != expected:
                    raise ValueError(f"Wheel profile content changed: {iid}/{name}")
    run = ROOT / "experiments" / exp_id
    run.mkdir()
    for name in ("config", "splits", "logs", "artifacts"):
        (run / name).mkdir()
    sources = (
        "scripts/__init__.py",
        "scripts/runtime/__init__.py",
        "scripts/runtime/runtime_tools.py",
        "scripts/runtime/sandbox_storage.py",
        "scripts/validation/__init__.py",
        "scripts/validation/gold_health.py",
        "scripts/runtime/build_task_wheels.py",
        "runtime/eval.lock",
        "runtime/sandbox.lock",
        "runtime/Dockerfile.sandbox",
        "runtime/health.in",
        "runtime/health.lock",
        "runtime/Dockerfile.health",
        "runtime/build_health.sh",
        "runtime/Dockerfile.health-py312",
        "runtime/build_health_py312.sh",
        "data/sandbox/setup.py",
        "third_party/wheelhouse/download_manifest.json",
        "third_party/health-wheelhouse/download_manifest.json",
        "third_party/health-py312-wheelhouse/download_manifest.json",
        "third_party/compat-wheelhouse/download_manifest.json",
        "pyproject.toml",
        "uv.lock",
        "skills/gemma4-developer-agent/validation.md",
        "skills/gemma4-developer-agent/experiments.md",
        "skills/gemma4-developer-agent/startup.md",
    )
    for source in sources:
        target = run / "config" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    split = ROOT / "experiments/_splits/cv_v1"
    shutil.copyfile(split / "manifest.json", run / "splits/manifest.json")
    if profile_manifest is not None:
        write_json(run / "config/task_wheel_profiles.json", profile_manifest)
    (run / "splits/eval_ids.txt").write_text("\n".join(ids) + "\n")
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=ROOT)
    (run / "config/working_tree.diff").write_bytes(diff)
    versions = {
        name: importlib.metadata.version(name)
        for name in ("swegemma", "adk-eval-core", "adk-submission", "google-adk", "docker")
    }
    plan = {
        "schema_version": "experiment_v2",
        "exp_id": exp_id,
        "parent_exp": args.parent_exp,
        "phase": "A",
        "run_type": "compatibility",
        "split_id": "cv_v1",
        "eval_protocol": args.protocol,
        "task_ids": ids,
        "seeds": [],
        "hypothesis": "Measure official gold-patch PASS and functional base rejection on every planned task",
        "single_change": "Evaluator-only environment health; no model, optimizer or training",
        "dataset_sha256": sha256(ROOT / "data/tasks.jsonl"),
        "split_manifest_sha256": sha256(split / "manifest.json"),
        "task_ids_sha256": sha256(run / "splits/eval_ids.txt"),
        "health_manifest_sha256": None,
        "health_manifest_reason": "This run constructs the mask",
        "model": None,
        "model_revision": None,
        "solver_artifacts": [],
        "solver_artifacts_reason": "No solver is instantiated; gold and tests stay evaluator-only",
        "git_commit": checked_output("git", "rev-parse", "HEAD"),
        "dirty_diff_sha256": sha256(run / "config/working_tree.diff") if diff else None,
        "harness": {
            "versions": versions,
            "docker_image": args.image,
            "docker_digest": image_digest,
        },
        "hardware": {"platform": checked_output("uname", "-sm"), "gpu": None},
        "effective_config": {
            "command_timeout_seconds": args.timeout,
            "network_mode": "none",
            "container_mem_limit": "4g",
            "container_cpus": 2,
            "jobs": args.jobs,
            "sandbox_storage": "isolated /data bind mounts"
            if args.data_storage
            else "Docker writable layer",
            "verbose_test_output": args.verbose_test_output,
            "isolate_httpbin_extras": args.isolate_httpbin_extras,
            "bootstrap_base_plugin_pin": bool(args.wheel_profiles and args.data_storage),
            "file_descriptor_limit": list(resource.getrlimit(resource.RLIMIT_NOFILE)),
            "wheel_profiles": str(args.wheel_profiles.relative_to(ROOT))
            if args.wheel_profiles
            else None,
        },
        "selection_rule": "Keep only infrastructure readiness; never infer a solver gain or drop failed IDs",
        "base_rule": "Nonzero test exit with a JUnit assertion failure and no collection errors; gold must pass official JUnit validation",
        "research_context": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256(p)}
            for p in (
                ROOT / "skills/gemma4-developer-agent" / name
                for name in ("validation.md", "experiments.md", "startup.md")
            )
        ],
        "config_hashes": {
            str(p.relative_to(run)): sha256(p)
            for p in sorted((run / "config").rglob("*"))
            if p.is_file()
        },
        "snapshot_hashes": {i: sha256(ROOT / "data/snapshots" / f"{i}.tgz") for i in ids},
        "task_wheel_hashes": {
            p.name: sha256(p) for p in sorted((ROOT / "data/wheels").glob("*.whl"))
        },
        "registered_at_utc": now.isoformat(),
    }
    write_json(run / "run.json", plan)
    if args.protocol == "gold_all":
        with (split / "final_access.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "timestamp_utc": now.isoformat(),
                        "exp_id": exp_id,
                        "purpose": "User-authorized all129 gold environment audit, no solver or model",
                        "candidate_hashes": [],
                        "revealed_fields": [
                            "Closed evaluator gold/base results; aggregate environment health only"
                        ],
                        "tuning_after_access": False,
                        "final_still_blind": False,
                        "evaluator_access": True,
                        "solutions_visible_to_optimizer": False,
                        "record_note": "Holdout raw patches, test output and per-task outcomes stay in .runtime/closed-health; no candidate evaluation or final model audit",
                    }
                )
                + "\n"
            )
    write_json(
        run / "metrics.json",
        {
            "schema_version": "experiment_v2",
            "status": "planned",
            "incomplete": True,
            "derived": None,
            "decision": "pending",
        },
    )
    (run / "experiment.md").write_text(
        f"# {exp_id} — Gold-patch environment health\n\n"
        "Contract: [experiment_v2](../../skills/gemma4-developer-agent/experiments.md). "
        "Validation: [cv_v1](../../skills/gemma4-developer-agent/validation.md).\n\n"
        "## Registered before execution\n\n"
        f"Phase A; compatibility; protocol `{args.protocol}`; {len(ids)} planned base/gold pairs. "
        f"Parent: `{args.parent_exp}`. No model, seed, optimizer, teacher or training.\n\n"
        f"Docker: `{args.image}`, digest `{image_digest}`. "
        f"{args.jobs} isolated CPU workers, network none, 4 GiB and 2 CPUs per container; "
        f"{args.timeout}s command timeout. "
        f"Data storage: `{args.data_storage}`; HTTPBin-extra isolation: `{args.isolate_httpbin_extras}`.\n\n"
        "Measure official gold PASS and strict functional base FAIL-to-gold PASS. "
        "Never count skipped required nodes as passing, modify tests/scorer, or drop failed IDs. "
        "No solver-gain or Kaggle-parity claim.\n\n"
        "[run.json](run.json) freezes dataset/snapshot/ID hashes, source and dependency "
        "manifests, versions, wheel profiles, consulted documents and effective settings. "
        "Inputs are copied into config/ and splits/.\n\n"
        "## Evidence and feedback\n\n"
        "[metrics.json](metrics.json) records lifecycle and aggregates; per_item.jsonl "
        "and artifacts/ retain development verification and JUnit. All129 held-out raw "
        "evidence stays under `.runtime/closed-health/<exp_id>/`; access is logged first. "
        "No hidden-test or gold fields enter a solver or tuning/training input. "
        "The all129 environment audit is not the final model audit and qualifies local blindness.\n"
    )
    index = ROOT / "experiments/README.md"
    index.write_text(
        index.read_text().replace(
            "No model inference or task evaluation has run yet.",
            "Evaluator-only health work is registered below; no model inference or solver baseline has run yet.",
        )
        + f"\n- [{exp_id}]({exp_id}/experiment.md): registered {args.protocol} gold health; lifecycle in metrics.json.\n"
    )
    return run


def verify_variant(
    task: Any, patch: str, variant: str, run: Path, args: argparse.Namespace
) -> dict[str, Any]:
    # The official evaluator dependencies exist only in the isolated Linux environment.
    from adk_submission import ModelRegistry  # ty: ignore[unresolved-import]
    from swegemma.config import EvalConfig  # ty: ignore[unresolved-import]
    from swegemma.deduplication import resolve_task_snapshot_paths  # ty: ignore[unresolved-import]
    from swegemma.harness.verification import verify_task  # ty: ignore[unresolved-import]
    from swegemma.sandbox import ContainerConfig, ContainerManager  # ty: ignore[unresolved-import]

    directory = run / "artifacts" / task.instance_id / variant
    directory.mkdir(parents=True)
    manager: Any = ContainerManager(ContainerConfig(image=args.image, timeout_seconds=args.timeout))
    if args.data_storage:
        from scripts.runtime.sandbox_storage import enable_data_storage

        enable_data_storage(
            manager,
            exclude_httpbin_extras=args.isolate_httpbin_extras and task.repo != "psf/requests",
            httpbin_wheel=pinned_httpbin_wheel(task.instance_id, args.wheel_profiles)
            if args.wheel_profiles
            else None,
        )
    original_exec = manager.exec
    commands = run / "logs" / f"{task.instance_id}-{variant}.jsonl"

    def capture_exec(container_id: str, command: str, *, timeout: int | None = None) -> Any:
        if args.verbose_test_output and "python3 -s -m pytest " in command:
            command = re.sub(r" -q$", " -vv", command)
        result = original_exec(container_id, command, timeout=timeout)
        with commands.open("a") as stream:
            stream.write(json.dumps({"command": command, "result": command_record(result)}) + "\n")
        if "python3 -s -m pytest " in command:
            match = re.search(r"--junitxml=([^\s]+)", command)
            if match:
                xml = original_exec(container_id, f"cat {match[1]} 2>/dev/null || true")
                (directory / "junit.xml").write_text(xml.stdout or "")
        return result

    # Observation only: exact arguments and results reach the original ContainerManager.
    # Keeping its original class also preserves the verifier's real-sandbox checks.
    manager.exec = capture_exec
    config = EvalConfig(
        tasks_path=ROOT / "data/tasks.jsonl",
        snapshots_dir=ROOT / "data/snapshots",
        results_dir=directory,
        submission_dir=run / "config",
        models=ModelRegistry(),
        image=args.image,
        wheels_dir=args.wheel_profiles / task.instance_id
        if args.wheel_profiles
        else ROOT / "data/wheels",
        timeout_seconds=args.timeout,
    )
    snapshot, base_snapshot, incremental = resolve_task_snapshot_paths(
        config.snapshots_dir, task.instance_id, task.repo
    )
    started = time.perf_counter()
    try:
        result = asyncio.run(
            verify_task(
                manager,
                config,
                task,
                snapshot,
                base_snapshot_path=base_snapshot,
                patch_path=incremental,
                agent_patch=patch,
                start_time=started,
            )
        )
        raw = result.model_dump(exclude={"trace"})
    except Exception as exc:
        logging.exception("Verifier failed for %s/%s", task.instance_id, variant)
        raw = {"resolved": False, "test_exit_code": -1, "error_message": str(exc)}
    finally:
        try:
            manager.cleanup_all()
        finally:
            manager.client.close()
    write_json(directory / "result.json", raw)
    return {
        "resolved": bool(raw.get("resolved")),
        "test_exit_code": raw.get("test_exit_code"),
        "error": raw.get("error") or raw.get("error_message"),
        "wall_seconds": time.perf_counter() - started,
        "junit": junit_counts(directory / "junit.xml"),
        "artifact_path": str(directory.relative_to(run)),
    }


def verify_pair(task: Any, run: Path, args: argparse.Namespace) -> dict[str, Any]:
    # The vendor cache always calls its base tar sp_base.tar, regardless of wheel directory.
    # Separate process-local temp roots prevent one dependency profile from reusing another.
    if args.wheel_profiles:
        manifest = json.loads((run / "config/task_wheel_profiles.json").read_text())
        wheels = manifest["tasks"][task.instance_id]["wheel_hashes"]
        # This tar contains only unpacked wheel bytes, not image/bootstrap packages.
        key = hashlib.sha256(json.dumps(wheels, sort_keys=True).encode()).hexdigest()
    else:
        key = run.name
    cache = ROOT / ".runtime/gold-health-cache" / key
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(cache)
    tempfile.tempdir = None
    evidence = run
    if args.protocol == "gold_all" and task.instance_id not in development_ids("dev", []):
        evidence = ROOT / ".runtime/closed-health" / run.name
        (evidence / "logs").mkdir(parents=True, exist_ok=True)
        # Raw command results and exception messages are retained below, without console leakage.
        logging.disable(logging.CRITICAL)
    base = verify_variant(task, "", "base", evidence, args)
    gold = verify_variant(task, task.patch, "gold", evidence, args)
    healthy, reason = health_outcome(base, gold)
    return {
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base": base,
        "gold": gold,
        "env_healthy": healthy,
        "health_reason": reason,
    }


def execute(run: Path, args: argparse.Namespace, ids: list[str]) -> None:
    from swegemma.models import Task  # ty: ignore[unresolved-import]

    tasks = {}
    for line in (ROOT / "data/tasks.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["instance_id"] in ids:
            tasks[row["instance_id"]] = Task(**row)
    if set(tasks) != set(ids):
        raise ValueError("Planned tasks are missing from the dataset")
    started = datetime.now(UTC).isoformat()
    write_json(
        run / "metrics.json",
        {
            "schema_version": "experiment_v2",
            "status": "running",
            "incomplete": True,
            "started_at_utc": started,
            "derived": None,
        },
    )
    rows = []
    dev_ids = set(development_ids("dev", []))
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        futures = [pool.submit(verify_pair, tasks[i], run, args) for i in ids]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            output = run / "per_item.jsonl"
            if args.protocol == "gold_all" and row["instance_id"] not in dev_ids:
                output = ROOT / ".runtime/closed-health" / run.name / "per_item.jsonl"
            with output.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {
                        "completed": len(rows),
                        "planned": len(ids),
                        "instance_id": row["instance_id"]
                        if row["instance_id"] in dev_ids
                        else "closed_evaluator",
                        "gold_passed": row["gold"]["resolved"],
                        "health_reason": row["health_reason"],
                    }
                ),
                flush=True,
            )
    healthy = sum(r["env_healthy"] for r in rows)
    gold_passed = sum(r["gold"]["resolved"] for r in rows)
    report: dict[str, Any] = {
        "n_planned": len(ids),
        "n_completed": len(rows),
        "gold_passed": gold_passed,
        "gold_pass_rate": gold_passed / len(ids),
        "evidence_policy": "Held-out raw evidence is closed; published per_item contains dev only"
        if args.protocol == "gold_all"
        else "Development evidence only",
        "functional_fail_to_pass": healthy,
        "health_reasons": dict(Counter(r["health_reason"] for r in rows)),
        "by_repo": {
            repo: {
                "n": sum(r["repo"] == repo for r in rows),
                "gold_passed": sum(r["repo"] == repo and r["gold"]["resolved"] for r in rows),
                "healthy": sum(r["repo"] == repo and r["env_healthy"] for r in rows),
            }
            for repo in sorted({r["repo"] for r in rows})
        },
    }
    if args.protocol == "gold_all":
        report["by_pool"] = {}
        for pool in ("dev", "selection", "final_holdout"):
            pool_ids = set(
                (ROOT / f"experiments/_splits/cv_v1/{pool}_ids.txt").read_text().splitlines()
            )
            selected = [row for row in rows if row["instance_id"] in pool_ids]
            report["by_pool"][pool] = {
                "n": len(selected),
                "gold_passed": sum(row["gold"]["resolved"] for row in selected),
                "healthy": sum(row["env_healthy"] for row in selected),
            }
    manifest = {
        "schema_version": "gold_health_v1",
        "exp_id": run.name,
        "split_id": "cv_v1",
        "eval_protocol": "dev" if args.protocol == "gold_all" else args.protocol,
        "provenance_sha256": sha256(run / "run.json"),
        "tasks": {
            r["instance_id"]: {
                "repo": r["repo"],
                "env_healthy": r["env_healthy"],
                "reason": r["health_reason"],
            }
            for r in sorted(rows, key=lambda r: r["instance_id"])
            if r["instance_id"] in dev_ids
        },
    }
    write_json(run / "artifacts/health_manifest.json", manifest)
    if args.protocol == "gold_all":
        closed = ROOT / ".runtime/closed-health" / run.name
        write_json(
            closed / "health_manifest.json",
            {
                **manifest,
                "eval_protocol": "gold_all",
                "tasks": {
                    r["instance_id"]: {
                        "repo": r["repo"],
                        "env_healthy": r["env_healthy"],
                        "reason": r["health_reason"],
                    }
                    for r in rows
                },
            },
        )
    write_json(
        run / "metrics.json",
        {
            "schema_version": "experiment_v2",
            "status": "done",
            "incomplete": False,
            "started_at_utc": started,
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "derived": None,
            "health": report,
            "decision": "keep" if healthy == len(ids) else "inconclusive",
            "decision_reason": "Environment evidence only; no solver gain",
        },
    )
    with (run / "experiment.md").open("a") as stream:
        stream.write(
            f"\nMeasured gold PASS: {gold_passed}/{len(ids)}. "
            f"Strict functional FAIL-to-PASS: {healthy}/{len(ids)}. "
            "See metrics.json for complete aggregates and per_item.jsonl for dev evidence; "
            "held-out details remain closed. Denominator retained.\n"
        )
    print(json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register evaluator-only gold/base environment checks without model inference."
    )
    parser.add_argument("--protocol", choices=("smoke", "dev", "gold_all"), default="dev")
    parser.add_argument("--allow-heldout-health", action="store_true")
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--exp-id")
    parser.add_argument("--parent-exp")
    parser.add_argument("--wheel-profiles", type=Path)
    parser.add_argument("--verbose-test-output", action="store_true")
    parser.add_argument("--data-storage", action="store_true")
    parser.add_argument("--isolate-httpbin-extras", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 8 or args.timeout <= 0:
        parser.error("Use 1..8 CPU workers and a positive command timeout")
    if args.isolate_httpbin_extras and not args.data_storage:
        parser.error("--isolate-httpbin-extras requires --data-storage")
    os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP="True", OTEL_SDK_DISABLED="true")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target_limit = max(soft, 16384)
    if hard != resource.RLIM_INFINITY:
        target_limit = min(target_limit, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (target_limit, hard))
    if args.wheel_profiles:
        args.wheel_profiles = args.wheel_profiles.resolve()
        if not args.wheel_profiles.is_relative_to(ROOT):
            parser.error("Wheel profiles must be inside the project")
    logging.basicConfig(level=logging.WARNING)
    ids = health_ids(args.protocol, args.task_id, allow_heldout_health=args.allow_heldout_health)
    run = register(args, ids)
    print(
        f"Registered {run.name}: {len(ids)} {args.protocol} tasks; no model inference", flush=True
    )
    try:
        execute(run, args, ids)
    except BaseException as exc:
        write_json(
            run / "metrics.json",
            {
                "schema_version": "experiment_v2",
                "status": "aborted",
                "incomplete": True,
                "derived": None,
                "decision": "inconclusive",
                "error": str(exc),
                "finished_at_utc": datetime.now(UTC).isoformat(),
            },
        )
        raise


if __name__ == "__main__":
    main()
