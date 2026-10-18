import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.curation import curate_export


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a separately audited human-approved SFT subset"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    result = curate_export(args.root, args.reviews, args.output, args.experiment)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"decisions", "provider_cost"}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
