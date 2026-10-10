import argparse
from pathlib import Path

from gemma4_agent.harnesses.staged_systems import build_staged_system


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze explicit sequential Gemma source-work stages."
    )
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--family", choices=["review", "expert"], required=True)
    parser.add_argument(
        "--mode", choices=["required", "conditional", "analyze", "repair"], required=True
    )
    parser.add_argument("--profile", choices=["medium", "deep"], default="medium")
    args = parser.parse_args()
    print(
        build_staged_system(
            args.source_run,
            args.output,
            args.variant,
            family=args.family,
            mode=args.mode,
            profile=args.profile,
        )
    )


if __name__ == "__main__":
    main()
