import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.quality_probes import run_public_probes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen public issue probes on clean base/fix")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--specification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_public_probes(args.root, args.specification, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
