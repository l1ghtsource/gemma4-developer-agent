import argparse
from pathlib import Path

from gemma4_agent.harnesses.patch_review import REVIEW_TRIGGERS, build_patch_review_fork


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze a baseline with fresh-context patch review."
    )
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--mode", choices=REVIEW_TRIGGERS, required=True)
    args = parser.parse_args()
    print(build_patch_review_fork(args.source_run, args.output, args.variant, mode=args.mode))


if __name__ == "__main__":
    main()
