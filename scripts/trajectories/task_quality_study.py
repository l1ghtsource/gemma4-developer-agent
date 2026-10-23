import argparse
import asyncio
from pathlib import Path

from gemma4_agent.trajectories.task_quality_study import run_task_quality_study


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one frozen private DeepSeek task-quality cohort"
    )
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run_task_quality_study(args.registration))


if __name__ == "__main__":
    main()
