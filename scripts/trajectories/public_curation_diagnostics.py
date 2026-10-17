import argparse
import asyncio
import fcntl
from pathlib import Path

from gemma4_agent.trajectories.public_curation_diagnostics import run_public_curation_quality


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare fresh joint and blind public candidate curation sources without training admission"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run_public_curation_quality(args.root, args.output, args.policies))


if __name__ == "__main__":
    main()
