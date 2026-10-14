import configparser
import fcntl
import json
import shutil
import sqlite3
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.curation import development_candidates
from gemma4_agent.data_pipeline.environment import infer_environment
from gemma4_agent.data_pipeline.models import Candidate, sha256, write_json
from gemma4_agent.data_pipeline.native_environment import (
    prepare_native_environment,
    supplemental_dependencies_hash,
)
from gemma4_agent.data_pipeline.source_wheelhouse import (
    has_local_requirements,
    has_source_requirements,
)
from gemma4_agent.data_pipeline.verification import implementation_hash


def audit_dependencies(
    source: Path, output: Path, *, resolve: bool, proxy: str, workers: int = 8
) -> dict[str, Any]:
    audit = output / "dependency-audit"
    audit.mkdir(parents=True, exist_ok=True)
    with (output / "runner.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(output / "queue.sqlite3")) as connection:
            rows = connection.execute(
                "SELECT task_id,candidate_hash FROM jobs "
                "WHERE state NOT IN ('native_accepted','functional_quarantine') ORDER BY task_id"
            ).fetchall()
        candidates = {candidate.task_id: candidate for candidate in development_candidates(source)}
        for task_id, candidate_hash in rows:
            if sha256(candidates[task_id].model_dump_json()) != candidate_hash:
                raise ValueError("Dependency audit candidate changed: " + task_id)
        started = time.time()
        profiles: dict[str, list[str]] = {}
        counts: Counter[str] = Counter()
        version = implementation_hash()
        inference_hash = sha256(
            "".join(
                sha256(Path(__file__).with_name(name).read_bytes())
                for name in ["environment.py", "snapshot_metadata.py"]
            )
        )
        queue_hash = sha256(json.dumps(rows))
        extra_hash = supplemental_dependencies_hash(output, [task_id for task_id, _ in rows])
        image_file = output / "native-python-images.json"
        image_hash = sha256(image_file.read_bytes()) if image_file.exists() else None

        def publish(phase: str) -> dict[str, Any]:
            status = {
                "phase": phase,
                "total_tasks": len(rows),
                "states": dict(counts),
                "unique_profiles": len(profiles),
                "elapsed_seconds": time.time() - started,
                "updated": time.time(),
                "implementation_sha256": version,
                "queue_inputs_sha256": queue_hash,
                "extra_dependencies_sha256": extra_hash,
                "native_python_images_sha256": image_hash,
                "miner_paused": True,
                "queue_mutated": False,
            }
            write_json(audit / "status.json", status)
            return status

        def inspect(candidate: Candidate) -> tuple[str, dict[str, Any]]:
            snapshot = source / "candidates" / candidate.task_id / "snapshot.tgz"
            extra = output / "extra-dependencies" / (candidate.task_id + ".json")
            checkpoint = audit / "tasks" / (candidate.task_id + ".json")
            try:
                stat = snapshot.stat()
                fingerprint = sha256(
                    json.dumps(
                        [
                            sha256(candidate.model_dump_json()),
                            inference_hash,
                            stat.st_size,
                            stat.st_mtime_ns,
                            sha256(extra.read_bytes()) if extra.exists() else None,
                        ]
                    )
                )
                if checkpoint.exists():
                    cached = json.loads(checkpoint.read_text())
                    if cached.get("fingerprint") == fingerprint:
                        return candidate.task_id, cached
                plan = infer_environment(
                    snapshot,
                    candidate,
                    metadata_cache=output / "snapshot-metadata" / (candidate.task_id + ".json"),
                )
                requirements = sorted(
                    set(
                        plan.requirements
                        + (json.loads(extra.read_text()) if extra.exists() else [])
                    )
                )
                key = sha256(
                    json.dumps(
                        [
                            requirements,
                            plan.requires_python,
                            plan.dependency_branches,
                            plan.install_paths,
                            plan.metadata_hashes,
                            sha256(snapshot.read_bytes())
                            if has_local_requirements(requirements)
                            else None,
                        ]
                    )
                )
                record = {
                    "state": "metadata_ready",
                    "profile": key,
                    "requirements": requirements,
                    "requires_python": plan.requires_python,
                    "dependency_branches": plan.dependency_branches,
                    "install_paths": plan.install_paths,
                    "source_dependencies": has_source_requirements(requirements),
                    "warnings": plan.warnings,
                    "metadata_hashes": plan.metadata_hashes,
                    "fingerprint": fingerprint,
                }
            except (ValueError, SyntaxError, KeyError, OSError, configparser.Error) as error:
                record = {"state": "metadata_unresolved", "error": str(error)}
            write_json(audit / "tasks" / (candidate.task_id + ".json"), record)
            return candidate.task_id, record

        publish("metadata")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(inspect, candidates[task_id]) for task_id, _ in rows]
            for future in as_completed(futures):
                task_id, record = future.result()
                counts[record["state"]] += 1
                if "profile" in record:
                    profiles.setdefault(record["profile"], []).append(task_id)
                publish("metadata")
        write_json(audit / "profiles.json", profiles)
        if not resolve:
            return publish("metadata_complete")
        default_image = json.loads((output / "launch.json").read_text())["python_image"]

        def prepare(key: str, tasks: list[str]) -> tuple[str, list[str], str]:
            task_id = tasks[0]
            extra = output / "extra-dependencies" / (task_id + ".json")
            try:
                if shutil.disk_usage(output).free < 200 * 1024**3:
                    raise RuntimeError(
                        "Dependency preparation waits for 200 GiB of free disk capacity"
                    )
                prepare_native_environment(
                    source / "candidates" / task_id / "snapshot.tgz",
                    candidates[task_id],
                    output=output,
                    default_image=default_image,
                    proxy=proxy,
                    extras=json.loads(extra.read_text()) if extra.exists() else [],
                    receipt=audit / "profiles" / (key + ".json"),
                )
                return key, tasks, "dependencies_ready"
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                receipt = audit / "profiles" / (key + ".json")
                previous = json.loads(receipt.read_text()) if receipt.exists() else {}
                write_json(
                    receipt,
                    {
                        "state": "dependencies_unresolved",
                        "error": str(error),
                        "tasks": tasks,
                        "attempts": previous.get("attempts", []),
                    },
                )
                return key, tasks, "dependencies_unresolved"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(prepare, key, tasks) for key, tasks in profiles.items()]
            for future in as_completed(futures):
                _key, tasks, state = future.result()
                counts["metadata_ready"] -= len(tasks)
                counts[state] += len(tasks)
                publish("resolution")
        return publish("complete")
