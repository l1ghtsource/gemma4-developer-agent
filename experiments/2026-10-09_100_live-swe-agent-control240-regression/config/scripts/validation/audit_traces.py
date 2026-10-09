import argparse
from pathlib import Path

from gemma4_agent.evaluation.trace_audit import audit_run
from scripts.runtime.research_state import write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit development actions, costs and patch failures."
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit_run(args.run), exclusive=True)


if __name__ == "__main__":
    main()
