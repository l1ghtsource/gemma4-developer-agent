import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.cohort import prepare_cohort
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.pipeline import export, run_collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze, collect, replay and export verified GLM teacher trajectories"
    )
    parser.add_argument("action", choices=["prepare", "run", "export"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int)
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
    elif args.action == "run":
        result = run_collection(args.output.resolve(), args.limit)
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
