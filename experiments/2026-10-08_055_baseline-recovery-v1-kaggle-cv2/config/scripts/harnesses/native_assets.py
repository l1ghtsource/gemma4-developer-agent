import argparse
import json
from pathlib import Path

from gemma4_agent.harnesses.native_assets import assemble_server_site, fetch_tool_wheels
from gemma4_agent.harnesses.native_opencode_assets import fetch_opencode_release
from gemma4_agent.harnesses.native_repograph import (
    prepare_repograph_agentless_source,
    prepare_repograph_source,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare locked offline native server assets.")
    parser.add_argument("--source", type=Path)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--tool-wheels", action="store_true")
    kind.add_argument("--opencode-release", action="store_true")
    kind.add_argument("--repograph-builder", action="store_true")
    kind.add_argument("--repograph-agentless", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repograph_builder or args.repograph_agentless:
        if args.source is None:
            parser.error("--source is required for RepoGraph assets")
        prepare = (
            prepare_repograph_source
            if args.repograph_builder
            else prepare_repograph_agentless_source
        )
        result = prepare(args.source, args.output)
    elif args.opencode_release:
        if args.source is None:
            parser.error("--source is required for OpenCode assets")
        result = fetch_opencode_release(args.source, args.output)
    elif args.tool_wheels:
        result = fetch_tool_wheels(args.output)
    else:
        if args.source is None:
            parser.error("--source is required for server assets")
        result = assemble_server_site(args.source, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
