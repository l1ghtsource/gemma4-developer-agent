import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.mass_verification import run_mass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify every deduplicated development candidate with a durable queue"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dedup", type=Path, required=True)
    parser.add_argument("--debian", type=Path, required=True)
    parser.add_argument("--package-proxy", required=True)
    parser.add_argument("--python-image", required=True)
    parser.add_argument("--prior", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--minimum-free-gib", type=int, default=200)
    parser.add_argument("--retry-environments", action="store_true")
    parser.add_argument("--dependency-seconds", type=float, default=300)
    parser.add_argument("--slow-workers", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run_mass(
                args.source.resolve(),
                args.output.resolve(),
                args.dedup.resolve(),
                workers=args.workers,
                proxy=args.package_proxy,
                debian=args.debian.resolve(),
                prior_roots=args.prior,
                python_image=args.python_image,
                max_attempts=args.max_attempts,
                minimum_free_gib=args.minimum_free_gib,
                retry_environments=args.retry_environments,
                dependency_seconds=args.dependency_seconds,
                slow_workers=args.slow_workers,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
