import argparse
import json
from pathlib import Path

from gemma4_agent.data_pipeline.environment_repair import (
    prepare_repair_system_packages,
    repair_environments,
    repair_workflow,
    resume_ready_corpus,
)
from scripts import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair and execute every unfinished task baseline while mining is stopped"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--debian", type=Path, required=True)
    parser.add_argument("--package-proxy", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--apply-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume-launch", type=Path)
    parser.add_argument("--prepare-system-packages", action="store_true")
    parser.add_argument("--workflow", action="store_true")
    args = parser.parse_args()
    if args.workflow:
        if args.apply_only or args.limit or args.prepare_system_packages:
            parser.error("--workflow cannot be combined with partial repair options")
        print(
            json.dumps(
                repair_workflow(
                    args.source.resolve(),
                    args.output.resolve(),
                    proxy=args.package_proxy,
                    debian=args.debian.resolve(),
                    workers=args.workers,
                    launch_path=args.resume_launch.resolve() if args.resume_launch else None,
                    project_root=ROOT,
                ),
                indent=2,
            )
        )
        return
    result = repair_environments(
        args.source.resolve(),
        args.output.resolve(),
        proxy=args.package_proxy,
        debian=args.debian.resolve(),
        workers=args.workers,
        apply_only=args.apply_only,
        limit=args.limit,
    )
    if args.prepare_system_packages:
        result["system_repositories"] = prepare_repair_system_packages(
            args.output.resolve(), args.package_proxy
        )
    if args.resume_launch and not args.apply_only:
        result["resume"] = resume_ready_corpus(
            args.source.resolve(),
            args.output.resolve(),
            args.package_proxy,
            args.resume_launch.resolve(),
            project_root=ROOT,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
