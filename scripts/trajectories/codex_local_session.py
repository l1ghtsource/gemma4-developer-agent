import argparse
import signal
import threading
from pathlib import Path

from gemma4_agent.trajectories.codex_local_session import run_codex_local_session


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Own one fresh observable Codex demonstration in the existing offline native SDK"
    )
    parser.add_argument("--public-task", type=Path, required=True)
    parser.add_argument("--task-packet-sha256", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docker-host", required=True)
    parser.add_argument("--public-policy", type=Path, required=True)
    parser.add_argument("--gemma-tokenizer", type=Path, required=True)
    parser.add_argument("--agent-run-id", required=True)
    parser.add_argument("--sdk-root", type=Path)
    parser.add_argument("--factory-wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    stop = threading.Event()

    def terminate(signum: int, frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    summary = run_codex_local_session(
        public_task_path=args.public_task,
        task_packet_sha256=args.task_packet_sha256,
        image_id=args.image_id,
        snapshot=args.snapshot,
        snapshot_sha256=args.snapshot_sha256,
        base_commit=args.base_commit,
        owner=args.owner,
        output=args.output,
        docker_host=args.docker_host,
        public_policy_path=args.public_policy,
        gemma_tokenizer=args.gemma_tokenizer,
        agent_run_id=args.agent_run_id,
        sdk_root=args.sdk_root,
        factory_wall_seconds=args.factory_wall_seconds,
        stop_event=stop,
    )
    if not summary["complete_source"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
