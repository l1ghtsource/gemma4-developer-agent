import fcntl
import json
import os
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, write_json


def verify_registration(experiment: Path) -> dict[str, Any]:
    """Require every registered execution byte and exactly the frozen ordered cohort."""
    run = json.loads((experiment / "run.json").read_text())
    registration = json.loads((experiment / "registrations/initial.json").read_text())
    if digest(experiment / "run.json") != registration["run_sha256"]:
        raise ValueError("Research registration changed")
    for name, expected in run["input_hashes"].items():
        if digest(experiment / name) != expected:
            raise ValueError("Frozen execution package changed: " + name)
    root = Path(run["cohort_root"])
    for name, expected in run["cohort_input_hashes"].items():
        if digest(root / name) != expected:
            raise ValueError("Frozen collection input changed: " + name)
    ids = json.loads((experiment / "splits/task_ids.json").read_text())
    actual = [
        json.loads(line)["instance_id"] for line in (root / "tasks.jsonl").read_text().splitlines()
    ]
    if (
        ids != actual
        or len(ids) != len(set(ids))
        or len(ids) != run["search_budget"]["planned_tasks"]
    ):
        raise ValueError("Registered task count or order changed")
    gate = experiment / run["compatibility_gate"]["path"]
    if not json.loads(gate.read_text())["passed"]:
        raise ValueError("Actual reasoning compatibility gate did not pass")
    return run


def verify_server(run: dict[str, Any]) -> None:
    if run.get("teacher_protocol", "glm_vllm") != "glm_vllm":
        raise ValueError(
            "The legacy local-server campaign cannot authenticate a DeepSeek API route"
        )
    pid = run["server_pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    required = (b"vllm serve", b"glm-5-3-flash", b"--port 9590", b"--max-model-len 131072")
    if (
        not all(part in command for part in required)
        or b"CUDA_VISIBLE_DEVICES=4,5,6,7" not in environment
    ):
        raise ValueError("Registered owned GLM service identity changed")


def execution_environment(experiment: Path, run: dict[str, Any]) -> dict[str, str]:
    source = experiment / "config/source"
    return os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "8",
        "PYTHONPATH": ":".join(
            [
                run["runtime_operations"]["teacher_dependencies"],
                str(experiment / "config/official-sdk"),
                str(source / "src"),
                str(source),
            ]
        ),
    }


def evict_completed_images(
    root: Path, ids: list[str], done: set[str], removed: set[str], log: Path
) -> None:
    """Remove completed owned-daemon aliases only; keep every exact archive pointer."""
    manifest = json.loads((root / "manifest.json").read_text())
    host = json.loads((root / "config.json").read_text())["docker_host"]
    archives = {
        iid: json.loads((Path(binding["evidence"]) / "image-archive.json").read_text())
        for iid, binding in manifest["bindings"].items()
    }
    pending_images = {archives[iid]["image_id"] for iid in ids if iid not in done}
    for iid in sorted(done - removed):
        image = archives[iid]["image_id"]
        if image in pending_images:
            continue
        tag = "gemma4-teacher:" + image.split(":")[-1][:24]
        inspected = subprocess.run(
            ["docker", "--host", host, "image", "inspect", tag],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if inspected.returncode:
            removed.add(iid)
            continue
        record = json.loads(inspected.stdout)[0]
        tags = record.get("RepoTags") or []
        owned = {tag, archives[iid].get("tag")}
        if any(value not in owned for value in tags):
            continue
        result = subprocess.run(
            ["docker", "--host", host, "image", "rm", *(tags or [record["Id"]])],
            capture_output=True,
            text=True,
            timeout=60,
        )
        with log.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "instance_id": iid,
                        "image_id": image,
                        "exit_code": result.returncode,
                        "stderr": result.stderr,
                        "at_utc": datetime.now(UTC).isoformat(),
                    }
                )
                + "\n"
            )
        if result.returncode == 0:
            removed.add(iid)


def run_campaign(experiment: Path, diagnostics: Path, *, preflight: bool = False) -> dict[str, Any]:
    """Own one worker pool, preserve interruptions, then repeat audit and finalize cost."""
    run = verify_registration(experiment)
    verify_server(run)
    if preflight:
        return {
            "passed": True,
            "inference_started": False,
            "planned": run["search_budget"]["planned_tasks"],
        }
    diagnostics.mkdir(parents=True, exist_ok=True)
    with (diagnostics / "campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = diagnostics / "state.json"
        root = Path(run["cohort_root"])
        if state_path.exists() or list(root.glob("artifacts/*/result.json")):
            raise ValueError("Never duplicate or silently resume a registered campaign")
        source = experiment / "config/source"
        python = run["runtime_operations"]["execution_python"]
        env = execution_environment(experiment, run)
        ids = json.loads((experiment / "splits/task_ids.json").read_text())
        state: dict[str, Any] = {
            "schema": "reasoning_sft_campaign_v1",
            "status": "running",
            "experiment": experiment.name,
            "pid": os.getpid(),
            "server_pid": run["server_pid"],
            "root": str(root),
            "planned": len(ids),
            "completed": 0,
            "provisional_accepted": 0,
            "workers": run["effective_config"]["workers"],
            "gpus": [4, 5, 6, 7],
            "reasoning_targets": True,
            "manual_record_selection": False,
            "fresh_all_stages": True,
            "run_sha256": digest(experiment / "run.json"),
            "started_at_utc": datetime.now(UTC).isoformat(),
        }
        write_json(state_path, state)
        child: subprocess.Popen[Any] | None = None
        removed: set[str] = set()

        def interrupted(signum: int, _: Any) -> None:
            raise InterruptedError(
                f"Campaign interrupted by signal {signum}; unknown usage retained"
            )

        previous = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            with (diagnostics / "collection.log").open("w") as output:
                child = subprocess.Popen(
                    [
                        python,
                        str(source / "scripts/runtime/legacy_archive_collect.py"),
                        "run",
                        "--output",
                        str(root),
                    ],
                    cwd=source,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                state["worker_pool_parent_pid"] = child.pid
                write_json(state_path, state)
                while child.poll() is None:
                    done = {
                        iid for iid in ids if (root / "artifacts" / iid / "result.json").exists()
                    }
                    state.update(
                        completed=len(done),
                        provisional_accepted=sum(
                            json.loads((root / "artifacts" / iid / "result.json").read_text())[
                                "accepted"
                            ]
                            for iid in done
                        ),
                        updated_at_utc=datetime.now(UTC).isoformat(),
                    )
                    write_json(state_path, state)
                    try:
                        evict_completed_images(
                            root, ids, done, removed, diagnostics / "image-cache.jsonl"
                        )
                    except Exception as exc:
                        write_json(diagnostics / "last-cache-error.json", {"error": str(exc)})
                    time.sleep(30)
            if child.returncode != 0:
                raise RuntimeError(
                    "Worker pool failed; preserve all checkpoints and interrupted usage"
                )
            if sum((root / "artifacts" / iid / "result.json").exists() for iid in ids) != len(ids):
                raise ValueError("Collection returned with an incomplete denominator")
            verify_registration(experiment)
            for name, command in [
                (
                    "final-audit",
                    [
                        "-m",
                        "scripts.trajectories.collect",
                        "audit",
                        "--output",
                        str(root),
                        "--require-complete",
                    ],
                ),
                (
                    "final-report",
                    [
                        "-m",
                        "scripts.trajectories.report",
                        "--output",
                        str(root),
                        "--experiment",
                        str(experiment),
                        "--require-complete",
                    ],
                ),
            ]:
                with (diagnostics / f"{name}.log").open("w") as output:
                    subprocess.run(
                        [python, *command],
                        cwd=source,
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            approval = json.loads((root / "automatic-approval.json").read_text())
            if not approval["complete"] or approval["dataset_sha256"] != digest(
                root / "sft-approved.jsonl"
            ):
                raise ValueError("Final automatic approval or dataset hash failed")
            state.update(
                status="complete",
                completed=len(ids),
                accepted=approval["accepted"],
                approved_dataset=str(root / "sft-approved.jsonl"),
                approved_sha256=digest(root / "sft-approved.jsonl"),
                finished_at_utc=datetime.now(UTC).isoformat(),
            )
            write_json(experiment / "artifacts/final-summary.json", state)
            evict_completed_images(root, ids, set(ids), removed, diagnostics / "image-cache.jsonl")
            verify_server(run)
            if os.getpgid(run["server_pid"]) != run["server_pid"]:
                raise ValueError("Owned inference process group changed")
            os.killpg(run["server_pid"], signal.SIGTERM)
            state["owned_server_stop_requested"] = True
        except Exception as exc:
            state.update(
                status="interrupted" if isinstance(exc, InterruptedError) else "failed",
                error=f"{type(exc).__name__}: {exc}",
                finished_at_utc=datetime.now(UTC).isoformat(),
            )
            raise
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                state["worker_pool_stop_requested"] = True
            write_json(state_path, state)
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        return state
