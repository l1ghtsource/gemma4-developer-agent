import argparse
from pathlib import Path

from gemma4_agent.harnesses.contract_systems import FEATURES, build_contract_system


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze comparable bounded-contract Gemma solvers."
    )
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--mode", choices=list(FEATURES), required=True)
    args = parser.parse_args()
    print(build_contract_system(args.source_run, args.output, args.variant, mode=args.mode))


if __name__ == "__main__":
    main()
