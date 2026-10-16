import argparse
import asyncio
import fcntl
from pathlib import Path

from gemma4_agent.trajectories.causal_quality_diagnostics import run_causal_quality


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure causal whole-original-thought retention on fresh quarantined sources"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "status.json").exists() or (args.output / "artifacts").exists():
            raise ValueError("Never reopen or resume a frozen causal retention comparison")
        asyncio.run(run_causal_quality(args.root, args.output, args.policies))


if __name__ == "__main__":
    main()
