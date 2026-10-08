import argparse
import json
from pathlib import Path

from gemma4_agent.evaluation.external_split import freeze_external
from scripts import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze or verify the exact external317 cv_v2 pool."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data/external317")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze_external(ROOT, args.data, check=args.check)))


if __name__ == "__main__":
    main()
