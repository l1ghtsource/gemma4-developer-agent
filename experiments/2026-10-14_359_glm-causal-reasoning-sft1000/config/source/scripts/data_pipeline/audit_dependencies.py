import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.dependency_audit import audit_dependencies


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit every unfinished miner task while holding its runner lock"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--package-proxy", required=True)
    parser.add_argument("--resolve", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_dependencies(
                args.source.resolve(),
                args.output.resolve(),
                resolve=args.resolve,
                proxy=args.package_proxy,
                workers=args.workers,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
