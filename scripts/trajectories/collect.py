import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.audit import audit_export
from gemma4_agent.trajectories.cohort import (
    prepare_cohort,
    prepare_reused_originals,
    revise_cohort,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.pipeline import export, run_collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze, collect, replay and export verified GLM teacher trajectories"
    )
    parser.add_argument("action", choices=["prepare", "revise", "reuse", "run", "export", "audit"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--ids-file", type=Path, help="JSON list of frozen task IDs for a registered search cohort"
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.release is None or args.config is None or args.policy is None:
            parser.error("prepare requires --release, --config and --policy")
        result = prepare_cohort(
            args.release,
            args.output,
            CollectionConfig.model_validate_json(args.config.read_text()),
            args.exclude_manifest,
            args.policy,
        )
    elif args.action == "revise":
        if args.parent is None or args.config is None or args.policy is None:
            parser.error("revise requires --parent, --config and --policy")
        result = revise_cohort(
            args.parent,
            args.output,
            CollectionConfig.model_validate_json(args.config.read_text()),
            args.policy,
        )
    elif args.action == "reuse":
        if args.parent is None or args.config is None or args.policy is None:
            parser.error("reuse requires --parent, --config and --policy")
        result = prepare_reused_originals(
            args.parent,
            args.output,
            CollectionConfig.model_validate_json(args.config.read_text()),
            args.policy,
        )
    elif args.action == "run":
        result = run_collection(
            args.output.resolve(),
            args.limit,
            json.loads(args.ids_file.read_text()) if args.ids_file else None,
        )
    elif args.action == "audit":
        result = audit_export(args.output.resolve(), require_complete=args.require_complete)
    else:
        result = export(args.output.resolve())
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"bindings", "failures", "rejected"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
