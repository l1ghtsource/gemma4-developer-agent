import fcntl
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from gemma4_agent.data_pipeline.curation import development_candidates
from gemma4_agent.data_pipeline.dependency_audit import audit_dependencies
from gemma4_agent.data_pipeline.dependency_budget import DependencyDeferred
from gemma4_agent.data_pipeline.dependency_errors import transient_dependency_failure
from gemma4_agent.data_pipeline.dependency_gate import (
    environment_implementation_hash,
    environment_inputs_hash,
)
from gemma4_agent.data_pipeline.mass_verification import (
    VerificationQueue,
    maintain_builder_cache,
    missing_packages,
    process_job,
)
from gemma4_agent.data_pipeline.models import Candidate, PipelineConfig, sha256, write_json
from gemma4_agent.data_pipeline.native_environment import (
    native_images,
    supplemental_dependencies_hash,
)
from gemma4_agent.data_pipeline.native_system import prepare_debian_repository
from gemma4_agent.data_pipeline.verification import implementation_hash

SYSTEM_LIBRARIES = {
    "libGL.so": "libgl1",
    "libEGL.so": "libegl1",
    "libGLESv2.so": "libgles2",
    "GL ES 2.0 library not found": "libgles2",
    "libgomp.so": "libgomp1",
    "libsndfile.so": "libsndfile1",
}


def prepare_repair_system_packages(output: Path, proxy: str) -> dict[str, str]:
    with (output / "runner.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        image_file = output / "native-python-images.json"
        original = image_file.read_bytes()
        images = native_images(output, "")
        packages = sorted(
            {
                *SYSTEM_LIBRARIES.values(),
                "rsync",
                "ffmpeg",
                "graphviz",
                "postgresql",
                "redis-server",
            }
        )
        repositories: dict[str, str] = {}
        for image in images:
            suite = "bookworm" if int(image.get("glibc_minor", "41")) <= 36 else "trixie"
            if suite not in repositories:
                key = sha256(json.dumps([suite, image["image"], packages]))[:20]
                target = output / "system-packages" / key
                prepare_debian_repository(
                    target, image=image["image"], suite=suite, proxy=proxy, packages=packages
                )
                repositories[suite] = str(target)
            image["debian_repository"] = repositories[suite]
        if image_file.read_bytes() != original:
            raise ValueError("Native Python profiles changed during system package preparation")
        write_json(
            output / "environment-readiness/system-repository-change.json",
            {
                "previous_profiles": json.loads(original),
                "new_profiles": images,
                "packages": packages,
                "prepared_at": time.time(),
            },
        )
        write_json(image_file, images)
        return repositories


def check_readiness_evidence(record: dict[str, Any]) -> None:
    receipt = Path(record["receipt"])
    readiness = json.loads(receipt.read_text())
    task = readiness["task_id"]
    stage = readiness["baseline"]
    directory = receipt.parent / "candidates" / task / "verification/base-0"
    if (
        readiness.get("state") != "environment_ready"
        or sha256((directory / "run.log").read_bytes()) != stage["log_sha256"]
        or sha256((directory / "junit.xml").read_bytes()) != stage["junit_sha256"]
    ):
        raise ValueError("Baseline readiness evidence changed")


def repair_workflow(
    source: Path,
    output: Path,
    *,
    proxy: str,
    debian: Path,
    workers: int,
    launch_path: Path | None,
    project_root: Path,
) -> dict[str, Any]:
    status_path = output / "environment-readiness/workflow.json"
    status: dict[str, Any] = {"started_at": time.time(), "miner_paused": True}

    def publish(phase: str) -> None:
        write_json(status_path, {**status, "phase": phase, "updated": time.time()})

    try:
        publish("applying_observed_repairs")
        status["observed_repairs"] = repair_environments(
            source, output, proxy=proxy, debian=debian, workers=workers, apply_only=True
        )
        publish("preparing_system_packages")
        for attempt in range(3):
            try:
                status["system_repositories"] = prepare_repair_system_packages(output, proxy)
                break
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                if attempt == 2 or not transient_dependency_failure(error):
                    raise
                time.sleep(30 * (attempt + 1))
        publish("checking_baselines")
        status["readiness"] = repair_environments(
            source, output, proxy=proxy, debian=debian, workers=workers
        )
        if launch_path:
            publish("checking_resume_gate")
            status["resume"] = resume_ready_corpus(
                source, output, proxy, launch_path, project_root=project_root
            )
            status["miner_paused"] = not status["resume"]["resumed"]
        publish("complete")
        return status
    except Exception as error:
        status["error"] = f"{type(error).__name__}: {error}"
        publish("repair_failed")
        raise


def observed_repairs(root: Path, candidate: Candidate) -> dict[str, list[str]]:
    paths = sorted((root / "candidates").glob("*/verification/base-*/run.log"))
    paths += sorted((root / "candidates").glob("*/build/build.log"))
    text = "\n".join(path.read_text(errors="replace") for path in paths)
    own_name = canonicalize_name(candidate.repo.rsplit("/", 1)[-1])
    requirements = {
        value
        for value in missing_packages(root, baseline_only=True)
        if canonicalize_name(Requirement(value).name) != own_name
    }
    if "mcp.server.fastmcp" in text and "FastMCP was renamed" in text:
        requirements.add("mcp<2")
    if "ModuleNotFoundError: No module named 'imp'" in text:
        requirements.add("python<3.12")
    packages = {package for marker, package in SYSTEM_LIBRARIES.items() if marker in text}
    for executable, package in {"rsync": "rsync", "ffmpeg": "ffmpeg", "dot": "graphviz"}.items():
        if re.search(r"No such file or directory: ['\"]" + executable + r"['\"]", text):
            packages.add(package)
    services = set()
    if "redis.exceptions.ConnectionError" in text and any(
        port in text for port in ["6379", "localhost"]
    ):
        services.add("redis")
        packages.add("redis-server")
    if any(
        marker in text
        for marker in [
            "psycopg2.OperationalError",
            "psycopg.OperationalError",
            "django.db.utils.OperationalError",
        ]
    ) and any(marker in text for marker in ["5432", ".s.PGSQL"]):
        services.add("postgresql")
        packages.add("postgresql")
    return {
        "requirements": sorted(requirements),
        "system_packages": sorted(packages),
        "services": sorted(services),
    }


def apply_observed_repairs(output: Path, candidate: Candidate, root: Path) -> bool:
    repairs = observed_repairs(root, candidate)
    changed = False
    extras_path = output / "extra-dependencies" / (candidate.task_id + ".json")
    extras = json.loads(extras_path.read_text()) if extras_path.exists() else []
    additions = sorted(set(extras) | set(repairs["requirements"]))
    if additions != sorted(extras):
        write_json(extras_path, additions)
        changed = True
    if repairs["system_packages"] or repairs["services"]:
        runtime_path = output / "runtime-profiles" / (candidate.task_id + ".json")
        runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
        repository = runtime.setdefault("repository", {})
        original = repository.get("system_packages", [])
        packages = sorted(set(original) | set(repairs["system_packages"]))
        services = sorted(set(repository.get("services", [])) | set(repairs["services"]))
        previous = json.dumps(runtime, sort_keys=True)
        repository["system_packages"] = packages
        if services:
            repository["services"] = services
        if "postgresql" in services:
            runtime["runtime_user"] = "postgres"
            environment = repository.setdefault("environment", {})
            environment.setdefault("PGHOST", "127.0.0.1")
            environment.setdefault("PGUSER", "postgres")
        if json.dumps(runtime, sort_keys=True) != previous:
            write_json(runtime_path, runtime)
            changed = True
    return changed


def repair_environments(
    source: Path,
    output: Path,
    *,
    proxy: str,
    debian: Path,
    workers: int = 8,
    apply_only: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    if not 1 <= workers <= 16 or (limit is not None and limit < 1):
        raise ValueError("Environment repair requires 1..16 workers and a positive optional limit")
    if not (output / "stop-after-active-jobs").exists():
        raise ValueError("Stop mining before repairing its environments")
    directory = output / "environment-readiness"
    directory.mkdir(exist_ok=True)
    with (output / "runner.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = VerificationQueue(output / "queue.sqlite3")
        rows = [
            row
            for row in queue.rows()
            if row["state"] not in {"native_accepted", "functional_quarantine"}
        ]
        candidates = {candidate.task_id: candidate for candidate in development_candidates(source)}
        for row in rows:
            if row["candidate_hash"] != sha256(candidates[row["task_id"]].model_dump_json()):
                raise ValueError("Repair candidate changed: " + row["task_id"])
        changed = []
        for row in rows:
            path = Path(row["result_path"]) if row["result_path"] else None
            if (
                path
                and path.name == "verification.json"
                and path.is_file()
                and apply_observed_repairs(
                    output, candidates[row["task_id"]], path.parent.parent.parent
                )
            ):
                changed.append(row["task_id"])
        observed_path = directory / "observed-repairs.json"
        previous = json.loads(observed_path.read_text()) if observed_path.exists() else {}
        changed_total = sorted(set(previous.get("changed_tasks", [])) | set(changed))
        write_json(
            observed_path,
            {
                "changed_tasks": changed_total,
                "changed_this_pass": changed,
                "time": time.time(),
            },
        )
        if apply_only:
            return {
                "phase": "observed_repairs_applied",
                "changed_tasks": len(changed_total),
                "changed_this_pass": len(changed),
                "total_tasks": len(rows),
            }
        template = PipelineConfig.model_validate_json((source / "config.json").read_text())
        template = template.model_copy(
            update={
                "python_image": json.loads((output / "launch.json").read_text())["python_image"]
            }
        )
        code_hash = implementation_hash()
        environment_hash = environment_implementation_hash()
        counts: Counter[str] = Counter()
        started = time.time()
        selected = rows[:limit] if limit else rows
        maintenance_lock = threading.Lock()
        last_maintenance = [0.0]
        running_jobs: dict[str, float] = {}
        running_lock = threading.Lock()
        queue_hash = sha256(json.dumps([(row["task_id"], row["candidate_hash"]) for row in rows]))
        image_file = output / "native-python-images.json"
        image_hash = sha256(image_file.read_bytes()) if image_file.exists() else None

        def publish(phase: str) -> dict[str, Any]:
            with running_lock:
                active = dict(running_jobs)
            status = {
                "phase": phase,
                "total_tasks": len(rows),
                "selected_tasks": len(selected),
                "states": dict(counts),
                "running_jobs": active,
                "updated": time.time(),
                "elapsed_seconds": time.time() - started,
                "implementation_sha256": code_hash,
                "queue_inputs_sha256": queue_hash,
                "extra_dependencies_sha256": supplemental_dependencies_hash(
                    output, [row["task_id"] for row in rows]
                )
                if phase in {"complete", "partial"}
                else None,
                "native_python_images_sha256": image_hash,
                "queue_mutated": False,
                "functional_acceptance": False,
                "miner_paused": True,
            }
            write_json(directory / "status.json", status)
            return status

        def inspect(row: dict[str, Any]) -> str:
            with maintenance_lock:
                if time.monotonic() - last_maintenance[0] > 300:
                    maintain_builder_cache(output)
                    last_maintenance[0] = time.monotonic()
            task = row["task_id"]
            checkpoint = directory / "tasks" / (task + ".json")
            fingerprint = environment_inputs_hash(output, task, environment_hash)
            if checkpoint.exists():
                cached = json.loads(checkpoint.read_text())
                if (
                    cached.get("fingerprint") == fingerprint
                    and cached.get("state") == "environment_ready"
                ):
                    check_readiness_evidence(cached)
                    return cached["state"]
            result: dict[str, Any] = {}
            for iteration in range(3):
                if shutil.disk_usage(output).free < 200 * 1024**3:
                    result = {
                        "state": "environment_unresolved",
                        "error": "Repair waits for 200 GiB free disk capacity",
                    }
                    break
                fingerprint = environment_inputs_hash(output, task, environment_hash)
                root = directory / "attempts" / task / (fingerprint + f"-{iteration}")
                try:
                    state, receipt, detail = process_job(
                        candidates[task],
                        row,
                        source=source,
                        output=output,
                        template=template,
                        proxy=proxy,
                        debian=debian,
                        max_attempts=row["attempts"] + 1,
                        code_hash=code_hash,
                        dependency_seconds=600,
                        environment_code_hash=environment_hash,
                        baseline_only=True,
                        attempt_root=root,
                    )
                    result = {"state": state, "receipt": str(receipt), "detail": detail}
                    if state == "environment_ready":
                        break
                except DependencyDeferred as error:
                    result = {"state": "environment_deferred", "reason": error.reason}
                    break
                except Exception as error:
                    result = {
                        "state": "environment_unresolved",
                        "error": f"{type(error).__name__}: {error}",
                    }
                if not apply_observed_repairs(output, candidates[task], root):
                    break
            write_json(
                checkpoint,
                {
                    **result,
                    "fingerprint": fingerprint,
                    "task_id": task,
                    "updated": time.time(),
                    "functional_acceptance": False,
                },
            )
            return result["state"]

        def tracked_inspect(row: dict[str, Any]) -> str:
            task = row["task_id"]
            with running_lock:
                running_jobs[task] = time.time()
            try:
                return inspect(row)
            finally:
                with running_lock:
                    running_jobs.pop(task, None)

        publish("checking_baselines")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = selected
            for wave in range(3):
                futures = {pool.submit(tracked_inspect, row): row for row in pending}
                pending = []
                while futures:
                    completed, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
                    for future in completed:
                        row = futures.pop(future)
                        state = future.result()
                        counts[state] += 1
                        if state == "environment_deferred" and wave < 2:
                            pending.append(
                                {**row, "budget_deferrals": row.get("budget_deferrals", 0) + 1}
                            )
                    publish("checking_baselines")
                if not pending:
                    break
                counts["environment_deferred"] -= len(pending)
                if counts["environment_deferred"] == 0:
                    del counts["environment_deferred"]
                publish("checking_baselines")
        return publish("complete" if len(selected) == len(rows) else "partial")


def resume_ready_corpus(
    source: Path, output: Path, proxy: str, launch_path: Path, *, project_root: Path
) -> dict[str, Any]:
    readiness = json.loads((output / "environment-readiness/status.json").read_text())
    total = readiness.get("total_tasks", 0)
    if (
        not total
        or readiness.get("phase") != "complete"
        or readiness.get("states", {}).get("environment_ready") != total
    ):
        return {"resumed": False, "reason": "Unfinished environments remain unresolved"}
    gate = json.loads((output / "dependency-repair-gate.json").read_text())
    if gate.get("runtime_blockers") or gate.get("task_holds"):
        return {"resumed": False, "reason": "Explicit platform or runtime holds remain unresolved"}
    audit = audit_dependencies(source, output, resolve=True, proxy=proxy, workers=8)
    hashes = [
        "implementation_sha256",
        "queue_inputs_sha256",
        "extra_dependencies_sha256",
        "native_python_images_sha256",
    ]
    if audit.get("states", {}).get("dependencies_ready") != total or any(
        audit.get(key) != readiness.get(key) for key in hashes
    ):
        return {"resumed": False, "reason": "Dependency audit does not match ready baseline inputs"}
    launch = json.loads(launch_path.read_text())
    arguments = launch["args"]
    if arguments[1:8] != [
        "run",
        "--locked",
        "--no-sync",
        "python",
        "-m",
        "scripts.data_pipeline.verify_corpus",
        "--source",
    ]:
        raise ValueError("Resume launch is not the saved miner command")
    for option, path in [("--source", source), ("--output", output)]:
        if Path(arguments[arguments.index(option) + 1]).resolve() != path:
            raise ValueError("Saved miner paths do not match the repaired queue")
    queue = VerificationQueue(output / "queue.sqlite3")
    with queue.connect() as db:
        db.execute(
            "UPDATE jobs SET ready_after=0,budget_deferrals=0,infrastructure_deferrals=0 WHERE state='pending'"
        )
    log = Path(launch["log"])
    offset = log.stat().st_size if log.exists() else 0
    (output / "stop-after-active-jobs").unlink()
    try:
        with log.open("ab") as out:
            child = subprocess.Popen(
                arguments,
                cwd=project_root,
                env=os.environ.copy(),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except BaseException:
        (output / "stop-after-active-jobs").write_text(
            "Miner launch failed after environment repair; inspect diagnostics.\n"
        )
        raise
    launch.update(
        pid=child.pid,
        started=time.time(),
        log_offset=offset,
        resume_reason="Every unfinished environment baseline and dependency audit passed",
    )
    write_json(launch_path, launch)
    return {"resumed": True, "pid": child.pid}
