import argparse
from pathlib import Path

from gemma4_agent.training.evaluate import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a frozen paired60 SWE benchmark after trained Gemma passes serving gates"
    )
    parser.add_argument("--plan", type=Path, required=True)
    run_benchmark(parser.parse_args().plan)


if __name__ == "__main__":
    main()
