import argparse
import json
from pathlib import Path

from gemma4_agent.training.data import prepare_training_data
from gemma4_agent.training.sft import run_sft


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train audited Gemma action trajectories with Transformers and TRL"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    for name in ("audited", "audit", "cv-manifest", "output"):
        prepare.add_argument("--" + name, type=Path, required=True)
    train = sub.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare_training_data(args.audited, args.audit, args.cv_manifest, args.output)
    else:
        result = run_sft(args.config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
