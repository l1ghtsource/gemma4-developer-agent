import argparse
from pathlib import Path

from gemma4_agent.data_pipeline.corpus_sync import sync_forever


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuously publish verified native tasks")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, action="append", default=[])
    parser.add_argument("--interval", type=float, default=60)
    args = parser.parse_args()
    # Resolve the parent only: output may already be the live publication symlink.
    output = args.output.absolute()
    sync_forever(
        args.run.resolve(),
        output.parent.resolve() / output.name,
        [path.resolve() for path in args.review_root],
        args.interval,
    )


if __name__ == "__main__":
    main()
