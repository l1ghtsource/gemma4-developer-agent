import fcntl
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
EXP = BASE / "experiments/2026-10-12_356_evidence-review-compression100"
DIAG = BASE / ".runtime/diagnostics/teacher-factory/20261012/evidence-compression100"
STATE = DIAG / "state.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hash(path: Path) -> str:
    value = hashlib.sha256()
    for file in sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ):
        value.update(str(file.relative_to(path)).encode())
        value.update(digest(file).encode())
    return value.hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat()


def save(state: dict) -> None:
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)


def verify(run: dict, registration: dict) -> None:
    if digest(EXP / "run.json") != registration["run_sha256"]:
        raise ValueError("Registered run changed")
    if digest(Path(__file__)) != run["controller_sha256"]:
        raise ValueError("Registered controller changed")
    if tree_hash(EXP / "config/source") != run["source_tree_sha256"]:
        raise ValueError("Frozen implementation changed")
    if tree_hash(EXP / "config/official-sdk") != run["official_sdk_tree_sha256"]:
        raise ValueError("Pinned official SDK changed")
    if digest(EXP / "splits/task_ids.json") != run["task_ids_sha256"]:
        raise ValueError("Fixed task IDs changed")
    for arm in run["arms"].values():
        root = Path(arm["root"])
        for name, key in (
            ("manifest.json", "manifest_sha256"),
            ("reused-inputs.json", "reused_inputs_sha256"),
            ("config.json", "config_sha256"),
        ):
            if digest(root / name) != arm[key]:
                raise ValueError("Frozen arm inputs changed")
    pid = run["server_pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    if (
        b"vllm serve" not in command
        or b"--port 9590" not in command
        or b"CUDA_VISIBLE_DEVICES=4,5,6,7" not in environment
    ):
        raise ValueError("Owned GLM server identity/GPU assignment changed")


def main() -> None:
    DIAG.mkdir(parents=True, exist_ok=True)
    lock = (DIAG / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if STATE.exists():
        raise ValueError("A controller has already been registered; no duplicate launch")
    run = json.loads((EXP / "run.json").read_text())
    registration = json.loads((EXP / "registrations/initial.json").read_text())
    verify(run, registration)
    ids = json.loads((EXP / "splits/task_ids.json").read_text())
    if len(ids) != 100:
        raise ValueError("Expected exact fixed100 cohort")
    source = EXP / "config/source"
    python = BASE / ".venv-eval/bin/python"
    env = os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PYTHONPATH": os.pathsep.join(
            (
                str(BASE / ".runtime/teacher-deps"),
                str(EXP / "config/official-sdk"),
                str(source / "src"),
                str(source),
            )
        ),
    }
    state = {
        "schema": "paired_compression100_controller_v1",
        "controller_pid": os.getpid(),
        "run_sha256": registration["run_sha256"],
        "status": "running",
        "started_at_utc": now(),
        "arms": {},
    }
    save(state)
    for name in ("E", "F"):
        verify(run, registration)
        root = Path(run["arms"][name]["root"])
        state["arms"][name] = {"status": "running", "started_at_utc": now()}
        save(state)
        with (DIAG / f"{name}-run.log").open("w") as log:
            result = subprocess.run(
                [
                    str(python),
                    "-m",
                    "scripts.trajectories.collect",
                    "run",
                    "--output",
                    str(root),
                    "--ids-file",
                    str(EXP / "splits/task_ids.json"),
                ],
                cwd=source,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        state["arms"][name]["run_returncode"] = result.returncode
        completed = sum((root / "artifacts" / iid / "result.json").exists() for iid in ids)
        state["arms"][name]["completed"] = completed
        if result.returncode or completed != 100:
            state["status"] = "failed"
            state["arms"][name]["status"] = "failed"
            save(state)
            return
        with (DIAG / f"{name}-audit.log").open("w") as log:
            audit = subprocess.run(
                [
                    str(python),
                    "-m",
                    "scripts.trajectories.collect",
                    "audit",
                    "--output",
                    str(root),
                    "--require-complete",
                ],
                cwd=source,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        state["arms"][name]["audit_returncode"] = audit.returncode
        if audit.returncode:
            state["status"] = "failed"
            state["arms"][name]["status"] = "audit_failed"
            save(state)
            return
        verdict = json.loads((root / "sft-audit.json").read_text())
        state["arms"][name].update(
            status="done",
            accepted=verdict["accepted"],
            additional_audit_rejections=verdict["additional_audit_rejections"],
            finished_at_utc=now(),
        )
        save(state)
    with (DIAG / "analysis.log").open("w") as log:
        analysis_process = subprocess.run(
            [
                str(python),
                "-m",
                "scripts.trajectories.compare",
                "--experiment",
                str(EXP),
                "--output",
                str(EXP / "analysis.json"),
                "--control",
                "E",
            ],
            cwd=source,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    state["analysis_returncode"] = analysis_process.returncode
    if analysis_process.returncode:
        state["status"] = "analysis_failed"
        save(state)
        return
    report = json.loads((EXP / "analysis.json").read_text())
    negative = run["quality_negative_instance_id"]
    qualified = []
    for name, row in report["arms"].items():
        row["known_semantic_counterexample_accepted"] = negative in row["accepted_ids"]
        if (
            not row["known_semantic_counterexample_accepted"]
            and row["fresh_provider_usage"]["complete_fresh_cost"]
            and row["manifest_full_cohort_complete"]
        ):
            qualified.append(name)
    selected = (
        min(
            qualified,
            key=lambda name: (
                -report["arms"][name]["audit_accepted"],
                report["arms"][name]["fresh_provider_usage"]["completion_tokens"],
            ),
        )
        if qualified
        else None
    )
    metrics = {
        "schema_version": "experiment_v2",
        "exp_id": EXP.name,
        "status": "done",
        "planned_outcomes": 200,
        "completed_outcomes": report["completed_outcomes"],
        "arms": report["arms"],
        "analysis_sha256": digest(EXP / "analysis.json"),
        "selected_arm": selected,
        "selection_scope": "One globally selected automatic policy, never a per-record union; manual diagnostic calibration is still possible",
        "manual_record_selection": False,
        "historical_parent_audited": 76,
        "historical_comparison_scope": "Adaptive older compression/serving protocol, not a contemporaneous isolated gain",
        "inherited_cost": "Parent353 has two unknown interrupted requests; fresh costs exclude all copied judging/teacher calls",
    }
    (EXP / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (EXP / "per_item.jsonl").open("w") as output:
        for name in ("E", "F"):
            root = Path(run["arms"][name]["root"])
            accepted = set(report["arms"][name]["accepted_ids"])
            for iid in ids:
                outcome = json.loads((root / "artifacts" / iid / "result.json").read_text())
                row = {
                    "schema": "compression_data_method_outcome_v1",
                    "arm": name,
                    "instance_id": iid,
                    "producer_accepted": outcome["accepted"],
                    "audit_accepted": iid in accepted,
                    "judgment_accepted": outcome.get("judging", {}).get("accepted"),
                    "compression_attempts": sum(
                        len(original.get("compressions", [])) for original in outcome["attempts"]
                    ),
                    "result_sha256": digest(root / "artifacts" / iid / "result.json"),
                    "failure_classes": report["arms"][name]["rejected_ids_and_reasons"].get(
                        iid, []
                    ),
                }
                output.write(json.dumps(row) + "\n")
    state.update(
        status="done",
        selected_arm=selected,
        metrics_sha256=digest(EXP / "metrics.json"),
        finished_at_utc=now(),
    )
    save(state)


if __name__ == "__main__":
    main()
