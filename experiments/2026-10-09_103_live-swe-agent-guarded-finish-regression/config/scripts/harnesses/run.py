import argparse
import json
import logging
import signal
from pathlib import Path

from gemma4_agent.harnesses.candidates import SOURCES, build_candidate, registration
from scripts import ROOT
from scripts.runtime.run_research import stop_run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze and register source-pinned ADK harness ports."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--method", choices=sorted(SOURCES), required=True)
    build.add_argument("--parent", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    register = commands.add_parser("register")
    register.add_argument("--compatibility", type=Path, required=True)
    evaluate = commands.add_parser(
        "evaluate", help="Probe then execute all frozen development tasks"
    )
    evaluate.add_argument("--candidate", type=Path, required=True)
    evaluate.add_argument("--port", type=int, required=True)
    evaluate.add_argument("--audit-port", type=int, required=True)
    tool_probe = commands.add_parser(
        "tools-probe", help="Exercise skill scripts in a synthetic Docker fixture"
    )
    tool_probe.add_argument("--candidate", type=Path, required=True)
    tool_probe.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, stop_run)
    signal.signal(signal.SIGINT, stop_run)
    if args.command == "build":
        print(
            build_candidate(
                ROOT, args.method, parent=args.parent.resolve(), output=args.output.resolve()
            )
        )
    elif args.command == "register":
        from gemma4_agent.evaluation.runner import register_baseline

        evidence = args.compatibility.resolve()
        plan = json.loads((evidence / "run.json").read_text())
        candidate = ROOT / plan["candidate_source"]
        print(register_baseline(evidence, registration=registration(candidate)))
    elif args.command == "evaluate":
        from gemma4_agent.harnesses.evaluate import evaluate

        print(evaluate(args.candidate.resolve(), port=args.port, audit_port=args.audit_port))
    else:
        from gemma4_agent.harnesses.compatibility import run_probe

        run_probe(args.candidate.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
