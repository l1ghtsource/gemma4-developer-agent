import argparse
from pathlib import Path

from gemma4_agent.data_pipeline.service import supervise


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervise a durable dataset collector")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A worker command is required")
    raise SystemExit(supervise(command, args.output))


if __name__ == "__main__":
    main()
