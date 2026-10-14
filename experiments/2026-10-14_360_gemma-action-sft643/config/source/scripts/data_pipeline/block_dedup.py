import argparse
import json
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.block_dedup import deduplicate_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Share identical blocks on Linux without changing file contents or paths"
    )
    parser.add_argument("--root", action="append", type=Path, required=True)
    parser.add_argument("--minimum-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--all-files", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def report(value: dict[str, Any]) -> None:
        partial = args.report.with_suffix(".partial")
        partial.write_text(json.dumps(value, indent=2) + "\n")
        partial.replace(args.report)

    result = deduplicate_files(
        args.root,
        minimum_bytes=args.minimum_bytes,
        all_files=args.all_files,
        apply=args.apply,
        report=report,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
