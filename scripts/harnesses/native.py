import argparse
import json
import logging
import signal
from pathlib import Path

from gemma4_agent.harnesses.native_campaign import (
    NATIVE_METHODS,
    execute_native,
    native_probe,
    register_native,
)
from scripts.runtime.run_research import stop_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate complete source-pinned upstream agents.")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe")
    evaluate = commands.add_parser("evaluate")
    for command in (probe, evaluate):
        command.add_argument("--method", choices=sorted(NATIVE_METHODS), required=True)
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--audit-port", type=int, required=True)
        command.add_argument(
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
        command.add_argument(
            "--probe-id", action="append", help="Development task for native compatibility"
        )
    run = commands.add_parser("run")
    run.add_argument("--experiment", type=Path, required=True)
    run.add_argument("--port", type=int, required=True)
    run.add_argument("--audit-port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, stop_run)
    signal.signal(signal.SIGINT, stop_run)
    if args.command in {"probe", "evaluate"}:
        proof = native_probe(
            args.method,
            port=args.port,
            audit_port=args.audit_port,
            probe_ids=args.probe_id,
            policy=args.policy,
        )
        if args.command == "evaluate":
            run = register_native(args.method, proof)
            print(json.dumps({"experiment": str(run), "probe": str(proof)}), flush=True)
            execute_native(run, port=args.port + 2, audit_port=args.audit_port + 2)
    else:
        execute_native(args.experiment.resolve(), port=args.port, audit_port=args.audit_port)


if __name__ == "__main__":
    main()
