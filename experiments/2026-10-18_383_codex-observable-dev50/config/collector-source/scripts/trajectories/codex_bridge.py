import argparse
import json
from pathlib import Path

from gemma4_agent.trajectories.codex_bridge import request_codex_bridge


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send one original observable-demonstration request to its existing SDK bridge"
    )
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    args = parser.parse_args()
    response = request_codex_bridge(args.socket, args.request_file.read_bytes())
    print(json.dumps(response, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
