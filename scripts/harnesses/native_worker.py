import argparse
import json
import traceback
from pathlib import Path

from gemma4_agent.harnesses.native_transport import NativeTransportError


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute a frozen native solver in its own runtime."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.input.read_text())
    try:
        if request["method"] == "mini-swe-agent":
            from gemma4_agent.harnesses.native_mini import run_mini

            result = run_mini(request, args.output)
        elif request["method"] == "live-swe-agent":
            from gemma4_agent.harnesses.native_live import run_live

            result = run_live(request, args.output)
        elif request["method"] == "swe-agent":
            from gemma4_agent.harnesses.native_swe import run_swe

            result = run_swe(request, args.output)
        elif request["method"] == "agentless":
            from gemma4_agent.harnesses.native_agentless import run_agentless

            result = run_agentless(request, args.output)
        elif request["method"] == "qwen-code":
            from gemma4_agent.harnesses.native_qwen import run_qwen

            result = run_qwen(request, args.output)
        elif request["method"] == "openhands":
            from gemma4_agent.harnesses.native_openhands import run_openhands

            result = run_openhands(request, args.output)
        elif request["method"] == "opencode":
            from gemma4_agent.harnesses.native_opencode import run_opencode

            result = run_opencode(request, args.output)
        elif request["method"] == "repograph-agentless":
            from gemma4_agent.harnesses.native_repograph_agentless import run_repograph_agentless

            result = run_repograph_agentless(request, args.output)
        else:
            raise ValueError(f"Unsupported native worker method: {request['method']}")
    except Exception as error:
        traceback.print_exc()
        result = {"patch": "", "error": f"{type(error).__name__}: {error}"}
        if isinstance(error, NativeTransportError):
            result["compatibility_error"] = True
        stats_path = args.output / "execution_stats.json"
        if stats_path.exists():
            result.update(json.loads(stats_path.read_text()))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
