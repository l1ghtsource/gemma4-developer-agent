import fcntl
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
EXP = BASE / "experiments/2026-10-12_355_indexed-review-compression20"
DIAG = BASE / ".runtime/diagnostics/teacher-factory/20261012/indexed-compression20"
STATE = DIAG / "state.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hash(path: Path) -> str:
    value = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"):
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
        for name, key in (("manifest.json", "manifest_sha256"), ("reused-inputs.json", "reused_inputs_sha256"), ("config.json", "config_sha256")):
            if digest(root / name) != arm[key]:
                raise ValueError("Frozen arm inputs changed")
    pid = run["server_pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    if b"vllm serve" not in command or b"--port 9590" not in command or b"CUDA_VISIBLE_DEVICES=4,5,6,7" not in environment:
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
    if len(ids) != 20:
        raise ValueError("Expected exact prior20 cohort")
    source = EXP / "config/source"
    python = BASE / ".venv-eval/bin/python"
    env = os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PYTHONPATH": os.pathsep.join((str(BASE / ".runtime/teacher-deps"), str(EXP / "config/official-sdk"), str(source / "src"), str(source))),
    }
    state = {"schema": "indexed_compression20_controller_v1", "controller_pid": os.getpid(), "run_sha256": registration["run_sha256"], "status": "running", "started_at_utc": now(), "arms": {}}
    save(state)
    for name in ("A", "E"):
        verify(run, registration)
        root = Path(run["arms"][name]["root"])
        state["arms"][name] = {"status": "running", "started_at_utc": now()}
        save(state)
        with (DIAG / f"{name}-run.log").open("w") as log:
            result = subprocess.run([str(python), "-m", "scripts.trajectories.collect", "run", "--output", str(root), "--ids-file", str(EXP / "splits/task_ids.json")], cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        state["arms"][name]["run_returncode"] = result.returncode
        completed = sum((root / "artifacts" / iid / "result.json").exists() for iid in ids)
        state["arms"][name]["completed"] = completed
        if result.returncode or completed != 20:
            state["status"] = "failed"
            state["arms"][name]["status"] = "failed"
            save(state)
            return
        with (DIAG / f"{name}-audit.log").open("w") as log:
            audit = subprocess.run([str(python), "-m", "scripts.trajectories.collect", "audit", "--output", str(root)], cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        state["arms"][name]["audit_returncode"] = audit.returncode
        if audit.returncode:
            state["status"] = "failed"
            state["arms"][name]["status"] = "audit_failed"
            save(state)
            return
        verdict = json.loads((root / "sft-audit.json").read_text())
        state["arms"][name].update(status="done", accepted=verdict["accepted"], additional_audit_rejections=verdict["additional_audit_rejections"], finished_at_utc=now())
        save(state)
    state.update(status="done", finished_at_utc=now())
    save(state)


if __name__ == "__main__":
    main()
