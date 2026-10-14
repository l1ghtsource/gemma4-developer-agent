import argparse
from pathlib import Path

from gemma4_agent.training.campaign import run_campaign


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wait for owned training capacity, gate TRL/LoRA, train a frozen candidate"
    )
    parser.add_argument("--plan", type=Path, required=True)
    run_campaign(parser.parse_args().plan)


if __name__ == "__main__":
    main()
