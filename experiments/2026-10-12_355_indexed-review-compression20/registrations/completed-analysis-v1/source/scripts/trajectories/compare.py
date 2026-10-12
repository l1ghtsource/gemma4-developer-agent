import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.comparison import compare_compression_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare registered frozen-original compression arms with complete IDs and fresh cost"
    )
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--control", default="A")
    args = parser.parse_args()
    report = compare_compression_experiment(args.experiment, args.output, args.control)
    print(
        json.dumps(
            {
                name: {
                    key: row[key]
                    for key in (
                        "completed",
                        "audit_accepted",
                        "first_compression_attempt_accepted",
                        "gains_vs_control",
                        "losses_vs_control",
                    )
                }
                for name, row in report["arms"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
