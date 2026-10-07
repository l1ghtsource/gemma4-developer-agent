import argparse
import fcntl
import importlib
import logging
import re
import signal
import sys
from pathlib import Path
from types import FrameType

from scripts import ROOT
from scripts.runtime.diagnostics import create_diagnostic
from scripts.runtime.runtime_tools import require_smoke_task


def stop_run(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt(f"Stop requested by signal {signum}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe, register and run a frozen candidate.")
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="Run one development compatibility task in .runtime")
    probe.add_argument("--task-id", default="httpx_3672")
    probe.add_argument(
        "--submission",
        type=Path,
        required=True,
        help="Candidate directory from an experiment or the downloaded official sample",
    )
    probe.add_argument("--label", default="no-lora-sample")
    register = sub.add_parser("register-baseline")
    register.add_argument("--compatibility", type=Path, required=True)
    selection = sub.add_parser(
        "register-selection", help="Register aggregate-only selection evaluation"
    )
    selection.add_argument("--parent", type=Path, required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--experiment", type=Path, required=True)
    for command in (probe, run_parser):
        command.add_argument("--port", type=int, default=8077)
        command.add_argument("--audit-port", type=int, default=8078)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, stop_run)
    signal.signal(signal.SIGINT, stop_run)
    sys.path.insert(0, str(ROOT / "src"))
    runner = importlib.import_module("gemma4_agent.evaluation.runner")
    if args.command == "register-baseline":
        print(runner.register_baseline(args.compatibility.resolve()))
        return
    if args.command == "register-selection":
        from gemma4_agent.evaluation.selection import register_selection

        print(register_selection(args.parent.resolve()))
        return
    if args.command == "probe":
        require_smoke_task(args.task_id)
        if not re.fullmatch(r"[a-z0-9-]+", args.label):
            raise ValueError("Candidate label must be a lowercase slug")
        binding, gpu = runner.preflight()
        run = create_diagnostic("research-compatibility")
        runner.populate(
            run,
            [args.task_id],
            binding,
            gpu,
            diagnostic=True,
            evidence=None,
            submission_source=args.submission.resolve(),
            candidate_label=args.label,
        )
        print(f"Diagnostic: {run}", flush=True)
    else:
        run = args.experiment.resolve()
        if not run.is_relative_to(ROOT / "experiments"):
            raise ValueError("Research run must be a registered experiment under this checkout")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{3}_[a-z0-9-]+", run.name):
            raise ValueError("Invalid experiment directory")
        from gemma4_agent.evaluation.selection import execution_run

        run = execution_run(run)
    with (run / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.execute(run, port=args.port, audit_port=args.audit_port)


if __name__ == "__main__":
    main()
