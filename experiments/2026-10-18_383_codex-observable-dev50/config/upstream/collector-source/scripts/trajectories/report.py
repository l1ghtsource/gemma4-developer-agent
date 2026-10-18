import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.report import record_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record actual verified trajectory outcomes and costs"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            record_experiment(
                args.output.resolve(),
                args.experiment.resolve(),
                require_complete=args.require_complete,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
