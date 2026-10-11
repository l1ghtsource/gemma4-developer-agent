import argparse
import json
from pathlib import Path

from gemma4_agent.evaluation.study_analysis import summarize_study
from scripts.runtime.research_state import write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare completed matched development study runs."
    )
    parser.add_argument(
        "pool", type=Path, help="The study pool.json containing registered experiments"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", help="Optional common control experiment name in the pool")
    args = parser.parse_args()
    pool = json.loads(args.pool.read_text())
    if pool["status"] != "done":
        raise ValueError("The study has not completed")
    write_json(
        args.output,
        summarize_study([Path(p) for p in pool["experiments"]], common_control=args.control),
        exclusive=True,
    )


if __name__ == "__main__":
    main()
