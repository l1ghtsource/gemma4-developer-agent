import argparse
import json
from pathlib import Path

from gemma4_agent.training.rl_pool import run_native_pool


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NativeSandbox pool with verified capture transports"
    )
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--transport-map", type=Path, required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    mapping = {int(k): v for k, v in json.loads(args.transport_map.read_text()).items()}
    raise SystemExit(run_native_pool(args.runtime, mapping, arguments))


if __name__ == "__main__":
    main()
