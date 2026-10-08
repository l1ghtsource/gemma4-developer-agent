import argparse
from pathlib import Path

from gemma4_agent.evaluation.failure_analysis import analyze_run
from scripts.runtime.research_state import write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze completed development traces without executing tasks."
    )
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    write_json(args.run / "artifacts/failure_analysis.json", analyze_run(args.run), exclusive=True)


if __name__ == "__main__":
    main()
