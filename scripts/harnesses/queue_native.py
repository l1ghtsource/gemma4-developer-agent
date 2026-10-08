import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from gemma4_agent.harnesses.native_campaign import NATIVE_METHODS
from scripts import ROOT
from scripts.runtime.diagnostics import create_diagnostic
from scripts.runtime.research_state import write_json
from scripts.runtime.runtime_tools import sha256


def process_start(pid: int) -> str | None:
    path = Path(f"/proc/{pid}/stat")
    if not path.exists():
        return None
    return path.read_text().rsplit(")", 1)[1].split()[19]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a native comparison after an owned GPU job exits."
    )
    parser.add_argument(
        "--after-experiment",
        "--after-run",
        dest="after_run",
        type=Path,
        required=True,
        help="Owned native comparison or compatibility diagnostic whose driver uses this GPU",
    )
    parser.add_argument("--gpu", choices=["4", "5", "6", "7"], required=True)
    parser.add_argument("--method", choices=sorted(NATIVE_METHODS), required=True)
    parser.add_argument(
        "--policy",
        choices=[
            "context-v1",
            "heredoc-v1",
            "swe-context-v1",
            "swe-environment-v1",
            "agentless-context-v1",
            "agentless-structure-v2",
            "provider-budget-v1",
            "qwen-context-v1",
            "qwen-goal-v2",
            "opencode-window-v2",
            "repograph-context-v1",
        ],
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--audit-port", type=int, required=True)
    parser.add_argument("--probe-id", action="append")
    args = parser.parse_args()
    parent = args.after_run.resolve()
    plan = json.loads((parent / "run.json").read_text())
    if plan["hardware"]["cuda_visible_devices"] != args.gpu:
        raise ValueError("Queued GPU must match the preceding experiment")
    status_path = parent / (
        "status.json" if plan["schema_version"] == "runtime_diagnostic_v1" else "metrics.json"
    )
    state = json.loads(status_path.read_text())
    parent_pid = state.get("pid")
    if not isinstance(parent_pid, int):
        raise ValueError("Preceding experiment has no runner PID")
    start = process_start(parent_pid)
    paths = [
        *(ROOT / "src/gemma4_agent/harnesses").glob("*.py"),
        *(ROOT / "scripts/harnesses").glob("*.py"),
    ]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    diagnostic = create_diagnostic("queued-native")
    write_json(
        diagnostic / "plan.json",
        {
            "parent": str(parent),
            "parent_pid": parent_pid,
            "parent_process_start": start,
            "gpu": args.gpu,
            "method": args.method,
            "policy": args.policy,
            "probe_ids": args.probe_id,
            "source_hashes": hashes,
            "quality_registration": "Only after the native compatibility probe; this file is an operational queue",
        },
        exclusive=True,
    )
    print(json.dumps({"queue": str(diagnostic), "waiting_for_pid": parent_pid}), flush=True)
    while start is not None and process_start(parent_pid) == start:
        time.sleep(30)
    state = json.loads(status_path.read_text())
    if state["status"] not in {"done", "aborted", "invalid"}:
        raise RuntimeError(
            "Preceding runner exited without a terminal status; inspect its GPU cleanup"
        )
    if any(sha256(ROOT / path) != digest for path, digest in hashes.items()):
        raise RuntimeError("Queued native implementation changed; refusing to run different inputs")
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES=args.gpu, PYTHONPATH="src", LITELLM_LOCAL_MODEL_COST_MAP="True"
    )
    command = [
        str(ROOT / ".venv-eval/bin/python"),
        "-m",
        "scripts.harnesses.native",
        "evaluate",
        "--method",
        args.method,
        "--port",
        str(args.port),
        "--audit-port",
        str(args.audit_port),
    ]
    if args.policy is not None:
        command.extend(["--policy", args.policy])
    for instance_id in args.probe_id or []:
        command.extend(["--probe-id", instance_id])
    with (diagnostic / "launch.log").open("w") as log:
        result = subprocess.run(
            command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT
        )
    write_json(
        diagnostic / "status.json",
        {"returncode": result.returncode, "status": "done" if result.returncode == 0 else "failed"},
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
