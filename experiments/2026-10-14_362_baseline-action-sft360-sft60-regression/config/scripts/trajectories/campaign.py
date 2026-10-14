import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.campaign import run_campaign


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Own one frozen teacher campaign and its final automatic audit"
    )
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_campaign(
                args.experiment.resolve(), args.diagnostics.resolve(), preflight=args.preflight
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
