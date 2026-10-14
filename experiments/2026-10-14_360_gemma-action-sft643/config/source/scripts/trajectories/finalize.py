import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.recovery import finalize_cleanup_timeout


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record a registered terminal Docker cleanup failure"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    result = finalize_cleanup_timeout(
        args.root.resolve(), args.experiment.resolve(), args.registration.resolve()
    )
    print(
        json.dumps(
            {
                "instance_id": result["instance_id"],
                "accepted": result["accepted"],
                "error": result["error"],
            }
        )
    )


if __name__ == "__main__":
    main()
