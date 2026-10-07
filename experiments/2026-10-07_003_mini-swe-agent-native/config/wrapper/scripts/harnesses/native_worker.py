import argparse
import json
import traceback
from pathlib import Path

from gemma4_agent.harnesses.native_mini import run_mini


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute a frozen native solver in its own runtime."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.input.read_text())
    try:
        result = run_mini(request, args.output)
    except Exception as error:
        traceback.print_exc()
        result = {"patch": "", "error": f"{type(error).__name__}: {error}"}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
