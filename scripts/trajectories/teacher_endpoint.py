import argparse
import asyncio
from pathlib import Path

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.teacher_endpoint import save_endpoint_inspection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover an explicit teacher route without model calls"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = CollectionConfig.model_validate_json(args.config.read_text())
    report = asyncio.run(save_endpoint_inspection(config, args.output))
    print({key: report[key] for key in ["passed", "model_calls", "reasoning_round_trip_proven"]})
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
