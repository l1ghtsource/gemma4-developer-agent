import argparse
import asyncio
import fcntl
from pathlib import Path

from gemma4_agent.trajectories.action_guidance_diagnostics import run_action_guidance_quality


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare fresh full-reference and JSON action guidance sources without training admission"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    args = parser.parse_args()
    with (args.output / "controller.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "status.json").exists() or (args.output / "artifacts").exists():
            raise ValueError("Never reopen or resume a frozen JSON action guidance comparison")
        asyncio.run(
            run_action_guidance_quality(
                args.root, args.output, args.policies, action_binding="json_proposal_or_read_v1"
            )
        )


if __name__ == "__main__":
    main()
