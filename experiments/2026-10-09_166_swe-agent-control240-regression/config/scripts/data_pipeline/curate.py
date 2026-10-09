import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.curation import deduplicate, prepare_verification
from gemma4_agent.data_pipeline.models import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deduplicate a development corpus and prepare verification"
    )
    parser.add_argument("command", choices=["dedup", "prepare"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dedup-output", type=Path)
    args = parser.parse_args()
    if args.command == "dedup":
        report = deduplicate(args.source.resolve(), args.output.resolve())
    else:
        if not args.config or not args.dedup_output:
            parser.error("prepare requires --config and --dedup-output")
        report = prepare_verification(
            args.source.resolve(),
            args.output.resolve(),
            load_config(args.config),
            args.dedup_output.resolve(),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
