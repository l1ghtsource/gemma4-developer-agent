import argparse
import asyncio
from pathlib import Path

from gemma4_agent.task_curation.runner import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a frozen task judge/repair/rejudge corpus")
    parser.add_argument("--registration", required=True, type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.registration))


if __name__ == "__main__":
    main()
