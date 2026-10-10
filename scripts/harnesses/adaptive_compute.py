import argparse
from pathlib import Path

from gemma4_agent.harnesses.adaptive_compute import (
    EXPERT_MODES,
    EXPERT_PROFILES,
    build_adaptive_compute_fork,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze a thin-root/fresh-expert Gemma system.")
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--mode", choices=EXPERT_MODES, required=True)
    parser.add_argument("--profile", choices=EXPERT_PROFILES, required=True)
    args = parser.parse_args()
    print(
        build_adaptive_compute_fork(
            args.source_run, args.output, args.variant, mode=args.mode, profile=args.profile
        )
    )


if __name__ == "__main__":
    main()
