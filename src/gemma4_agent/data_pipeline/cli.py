import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.collection import assert_no_competition_overlap, collect
from gemma4_agent.data_pipeline.export import export
from gemma4_agent.data_pipeline.models import load_config
from gemma4_agent.data_pipeline.review import record_review
from gemma4_agent.data_pipeline.verification import verify


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and verify historical GitHub tasks")
    parser.add_argument("command", choices=["collect", "verify", "review", "export"])
    parser.add_argument("--config", type=Path, default=Path("configs/data_pipeline/pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("data/pipelines/pilot-v2"))
    parser.add_argument("--task-id")
    parser.add_argument("--decision", choices=["accepted", "quarantine"])
    parser.add_argument("--note")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    config = load_config(args.config)
    assert_no_competition_overlap(config, Path("experiments/_splits/cv_v1/manifest.json"))
    if args.command == "review":
        if not args.task_id or not args.decision or not args.note:
            parser.error("review requires --task-id, --decision and --note")
        result = record_review(args.output.resolve(), args.task_id, args.decision, args.note)
    elif args.command == "export":
        result = export(config, args.output.resolve())
    else:
        runner = collect if args.command == "collect" else verify
        result = runner(config, args.output.resolve(), limit=args.limit)
    print(json.dumps(result, indent=2))
