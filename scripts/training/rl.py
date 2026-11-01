import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact-token NativeSandbox RLOO/PPO pipeline")
    sub = parser.add_subparsers(dest="action", required=True)
    update = sub.add_parser("update")
    update.add_argument("--config", type=Path, required=True)
    update.add_argument("--batch", type=Path, required=True)
    update.add_argument("--output", type=Path, required=True)
    online = sub.add_parser("online")
    online.add_argument("--config", type=Path, required=True)
    prepare = sub.add_parser("prepare")
    for name in (
        "source",
        "native-plan",
        "checkpoint",
        "base",
        "output",
        "project-root",
        "workspace",
    ):
        prepare.add_argument("--" + name, type=Path, required=True)
    prepare.add_argument("--iterations", type=int, required=True)
    prepare.add_argument("--tasks-per-update", type=int, default=8)
    args = parser.parse_args()
    if args.action == "prepare":
        from gemma4_agent.training.rl_prepare import prepare_native_runtime

        result = prepare_native_runtime(
            args.source,
            args.native_plan,
            args.checkpoint,
            args.base,
            args.output,
            args.project_root,
            args.workspace,
            args.iterations,
            args.tasks_per_update,
        )
        print(json.dumps(result, indent=2))
        return
    config = json.loads(args.config.read_text())
    if args.action == "update":
        from gemma4_agent.training.rl_trainer import train_exact_batch

        result = train_exact_batch(config, json.loads(args.batch.read_text()), args.output)
    else:
        from gemma4_agent.training.rl_native import run_native_online

        result = run_native_online(config)
    print(json.dumps({"checkpoint": str(result)}))


if __name__ == "__main__":
    main()
