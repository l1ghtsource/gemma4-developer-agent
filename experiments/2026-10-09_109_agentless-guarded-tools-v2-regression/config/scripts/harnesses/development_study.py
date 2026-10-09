import argparse
import signal
from pathlib import Path

from scripts import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run registered matched development regression studies."
    )
    parser.add_argument("specification", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base-port", type=int, default=8440)
    parser.add_argument(
        "--after", type=Path, help="Wait for an existing study pool.json and cleanup"
    )
    args = parser.parse_args()

    def stop(signum: int, frame: object) -> None:
        raise KeyboardInterrupt("Study interrupted by signal " + str(signum))

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    from gemma4_agent.evaluation.development_study import launch_study, wait_for_study

    if args.after:
        wait_for_study(args.after)
    launch_study(args.root, args.specification, base_port=args.base_port)


if __name__ == "__main__":
    main()
