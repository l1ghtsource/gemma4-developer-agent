import json
import os
import time
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, json_digest, write_json
from gemma4_agent.trajectories.sandbox import NativeSandbox


def finish_task_checkpoint(
    sandbox: NativeSandbox, result: dict[str, Any], checkpoint: Path, started: float
) -> None:
    """Keep a terminal operational rejection even when container cleanup raises."""
    try:
        sandbox.close()
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
        result["candidate_accepted_before_cleanup"] = result["accepted"]
        result["accepted"] = False
        result["cleanup_error"] = error
        if not result.get("error"):
            result["error"] = error
    result["wall_s"] = time.monotonic() - started
    write_json(checkpoint, result)


def completed_attempt_evidence(directory: Path) -> list[dict[str, Any]]:
    """Recover observed attempt facts without inferring unexecuted verification."""
    attempts = []
    for long_dir in sorted(directory.glob("teacher-*")):
        solve_path = long_dir / "solve.json"
        if not solve_path.exists():
            continue
        solve = json.loads(solve_path.read_text())
        attempt: dict[str, Any] = {
            "teacher_attempt": int(long_dir.name.split("-")[-1]),
            "solver_error": solve["error"],
            "compressions": [],
            "recovered_from_artifacts": True,
            "solve_sha256": digest(solve_path),
        }
        verification = long_dir / "verification/result.json"
        if verification.exists():
            attempt["verified"] = json.loads(verification.read_text())["passed"]
            attempt["verification_sha256"] = digest(verification)
        for short_dir in sorted(long_dir.glob("compressed-*")):
            failure = short_dir / "failure.json"
            short: dict[str, Any] = {
                "attempt": int(short_dir.name.split("-")[-1]),
                "recovered_from_artifacts": True,
            }
            if failure.exists():
                short["error"] = json.loads(failure.read_text())["error"]
                short["failure_sha256"] = digest(failure)
            for name, field in [
                ("budget.json", "budget"),
                ("verification/result.json", "verified"),
            ]:
                path = short_dir / name
                if path.exists():
                    value = json.loads(path.read_text())
                    short[field] = value["passed"] if field == "verified" else value
            attempt["compressions"].append(short)
        attempts.append(attempt)
    return attempts


def finalize_cleanup_timeout(root: Path, experiment: Path, registration: Path) -> dict[str, Any]:
    """Append one explicit failed outcome after a byte-pinned, exited controller crash."""
    proof = json.loads(registration.read_text())
    run = json.loads((experiment / "run.json").read_text())
    if proof["schema"] != "teacher_cleanup_failure_finalization_v1":
        raise ValueError("Unsupported operational finalization registration")
    if digest(experiment / "run.json") != proof["run_sha256"]:
        raise ValueError("Registered collection changed")
    if Path(run["cohort_root"]).resolve() != root.resolve():
        raise ValueError("Registration belongs to another collection")
    if digest(root / "manifest.json") != proof["manifest_sha256"]:
        raise ValueError("Registered cohort changed")
    manifest = json.loads((root / "manifest.json").read_text())
    for name, field in [("tasks.jsonl", "tasks_sha256"), ("config.json", "config_sha256")]:
        if digest(root / name) != manifest[field]:
            raise ValueError("Frozen cohort input changed: " + name)
    for name, expected in run["input_hashes"].items():
        if digest(experiment / name) != expected:
            raise ValueError("Frozen collection input changed: " + name)
    for name, expected in proof["source_hashes"].items():
        if digest(registration.parent / name) != expected:
            raise ValueError("Registered finalizer source changed: " + name)
    controller = json.loads((root / "controller.json").read_text())
    if controller["pid"] != proof["controller_pid"]:
        raise ValueError("Controller identity differs")
    try:
        os.kill(controller["pid"], 0)
    except ProcessLookupError:
        pass
    else:
        raise ValueError("Wait for the original controller to exit")
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    missing = [
        row["instance_id"]
        for row in tasks
        if not (root / "artifacts" / row["instance_id"] / "result.json").exists()
    ]
    iid = proof["instance_id"]
    if missing != [iid]:
        raise ValueError("Finalization requires exactly the declared missing outcome")
    directory = root / "artifacts" / iid
    identity = directory / f"teacher-{proof['teacher_attempt']}"
    container = (
        "gemma4-teacher-" + json_digest([digest(root / "manifest.json")[:16], str(identity)])[:22]
    )
    log = experiment / "controller.log"
    if digest(log) != proof["controller_log_sha256"]:
        raise ValueError("Controller failure log changed")
    text = log.read_text()
    if (
        container != proof["container"]
        or f"['docker', 'rm', '-f', '{container}']" not in text
        or "subprocess.TimeoutExpired:" not in text
        or "sandbox.close()" not in text
    ):
        raise ValueError("Traceback does not prove this task's cleanup timeout")
    judgment_path = directory / "judging/result.json"
    judgment = json.loads(judgment_path.read_text())
    evidence = {
        "schema": proof["schema"],
        "registration_sha256": digest(registration),
        "controller_log_sha256": digest(log),
        "original_worker_checkpoint_missing": True,
        "rerun_or_new_inference": False,
        "unknown_task_wall_s": True,
        "unknown_unfinished_verification": True,
    }
    result = {
        "instance_id": iid,
        "accepted": False,
        "attempts": completed_attempt_evidence(directory),
        "judging": {
            "accepted": judgment["accepted"],
            "result_sha256": digest(judgment_path),
            "reason": judgment.get("reason") or judgment.get("decision", {}).get("reason"),
            "selected_attempt": judgment["selected_attempt"],
        },
        "error": "TimeoutExpired: Docker cleanup escaped the worker; terminal operational rejection",
        "wall_s": None,
        "operational_finalization": evidence,
    }
    write_json(directory / "worker-failure.json", evidence)
    with (directory / "result.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result
