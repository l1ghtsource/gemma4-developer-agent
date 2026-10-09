import argparse
import json
from datetime import date
from pathlib import Path

from gemma4_agent.data_pipeline.build import build
from gemma4_agent.data_pipeline.collection import assert_no_competition_overlap, collect
from gemma4_agent.data_pipeline.discovery import DiscoveryConfig, discover
from gemma4_agent.data_pipeline.export import export
from gemma4_agent.data_pipeline.fast_collection import fast_collect
from gemma4_agent.data_pipeline.models import load_config
from gemma4_agent.data_pipeline.queue import build_queue
from gemma4_agent.data_pipeline.review import record_review
from gemma4_agent.data_pipeline.verification import verify


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and verify historical GitHub tasks")
    parser.add_argument(
        "command",
        choices=["build", "discover", "queue", "collect", "mine", "verify", "review", "export"],
    )
    parser.add_argument(
        "--discovery-config", type=Path, default=Path("configs/data_pipeline/discovery.json")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data_pipeline/pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("data/pipelines/pilot-v2"))
    parser.add_argument("--task-id")
    parser.add_argument("--decision", choices=["accepted", "quarantine"])
    parser.add_argument("--note")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--queued", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--verification-workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--pr-limit", type=int, default=100)
    parser.add_argument("--repo-limit", type=int, default=0)
    parser.add_argument("--since", type=date.fromisoformat, default=date(2023, 10, 6))
    parser.add_argument("--until", type=date.fromisoformat, default=date(2026, 10, 6))
    args = parser.parse_args()
    config = load_config(args.config)
    assert_no_competition_overlap(config, Path("experiments/_splits/cv_v1/manifest.json"))
    if args.command == "build":
        if args.repo_limit:
            parser.error(
                "build indexes the complete pool; use queue for a bounded repository batch"
            )
        result = build(
            DiscoveryConfig.model_validate_json(args.discovery_config.read_text()),
            config,
            Path("experiments/_splits/cv_v1/manifest.json"),
            args.output.resolve(),
            since=args.since,
            until=args.until,
            pr_limit=args.pr_limit,
            max_tasks=args.max_tasks,
            workers=args.workers,
        )
    elif args.command == "mine":
        result = fast_collect(
            config, args.output.resolve(), max_tasks=args.max_tasks, workers=args.workers
        )
    elif args.command == "discover":
        result = discover(
            DiscoveryConfig.model_validate_json(args.discovery_config.read_text()),
            config,
            Path("experiments/_splits/cv_v1/manifest.json"),
            args.output.resolve(),
        )
    elif args.command == "queue":
        result = build_queue(
            config,
            args.output.resolve(),
            since=args.since,
            until=args.until,
            pr_limit=args.pr_limit,
            repo_limit=args.repo_limit,
        )
    elif args.command == "review":
        if not args.task_id or not args.decision or not args.note:
            parser.error("review requires --task-id, --decision and --note")
        result = record_review(args.output.resolve(), args.task_id, args.decision, args.note)
    elif args.command == "export":
        result = export(config, args.output.resolve())
    else:
        if args.command == "collect":
            result = collect(
                config,
                args.output.resolve(),
                limit=args.limit,
                queued=args.queued,
                max_tasks=args.max_tasks,
            )
        else:
            result = verify(
                config, args.output.resolve(), limit=args.limit, workers=args.verification_workers
            )
    print(json.dumps(result, indent=2))
