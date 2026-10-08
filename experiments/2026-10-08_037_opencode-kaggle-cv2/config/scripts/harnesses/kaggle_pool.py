import argparse
import signal
from pathlib import Path

from scripts import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate packaged Kaggle agents using shared batched Gemma inference."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--root", type=Path, default=ROOT)
    launch.add_argument("--workers-per-gpu", type=int, default=12)
    launch.add_argument("--base-port", type=int, default=12440)
    launch.add_argument("--reuse-probes", type=Path)
    launch.add_argument(
        "--profile-request", type=Path, help="Profile concurrency using a recorded dev request."
    )
    launch.add_argument("--budget-profile", choices=["andrey", "unlimited"], default="andrey")
    task = sub.add_parser("worker")
    task.add_argument("--root", type=Path, required=True)
    task.add_argument("--run", type=Path, required=True)
    task.add_argument("--iid", required=True)
    task.add_argument("--port", type=int, required=True)
    task.add_argument("--backend", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "launch":
        from gemma4_agent.evaluation.kaggle_pool import campaign

        def stop(signum: int, frame: object) -> None:
            raise KeyboardInterrupt("Campaign interrupted by signal " + str(signum))

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        campaign(
            args.root,
            args.workers_per_gpu,
            args.base_port,
            args.reuse_probes,
            args.profile_request,
            args.budget_profile,
        )
    else:
        from gemma4_agent.evaluation.kaggle_worker import worker

        worker(args.root, args.run, args.iid, args.port, args.backend)


if __name__ == "__main__":
    main()
