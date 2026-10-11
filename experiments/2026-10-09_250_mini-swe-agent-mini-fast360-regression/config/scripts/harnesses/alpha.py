import argparse
from pathlib import Path

from gemma4_agent.harnesses.alpha_candidates import VARIANTS, build_alpha, reallocate_candidate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze an alpha candidate or matched-budget reference."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--variant", choices=VARIANTS, required=True)
    build.add_argument("--reference", type=Path, action="append", required=True)
    build.add_argument("--output", type=Path, required=True)
    reference = commands.add_parser("reallocate")
    reference.add_argument("--source", type=Path, required=True)
    reference.add_argument("--parent", required=True)
    reference.add_argument("--variant", required=True)
    reference.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        print(build_alpha(args.variant, args.output, args.reference))
    else:
        print(reallocate_candidate(args.source, args.output, args.variant, parent_exp=args.parent))


if __name__ == "__main__":
    main()
