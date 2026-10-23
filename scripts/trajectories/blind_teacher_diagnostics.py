import argparse
import asyncio
import fcntl
from pathlib import Path

from gemma4_agent.trajectories.blind_teacher_diagnostics import run_blind_teacher_quality


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure fresh blind native DeepSeek trajectories under Gemma limits"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run_blind_teacher_quality(args.root, args.output, args.policies))


if __name__ == "__main__":
    main()
