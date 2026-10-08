import argparse
import json
import os
from pathlib import Path
from typing import Any


def main(native: dict[str, Any], *, read_only: bool = False) -> None:
    parser = argparse.ArgumentParser(
        description="Run transferred Agentless repository and patch utilities."
    )
    operations = ["tree", "outline", "context"]
    if not read_only:
        operations.append("apply")
    parser.add_argument("operation", choices=operations)
    parser.add_argument("--root", type=Path, default=Path("/workspace"))
    parser.add_argument("--path", type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int)
    parser.add_argument(
        "--commands", help="JSON list of native str_replace/insert command dictionaries"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    os.chdir(root)
    if args.operation == "tree":
        structure = native["create_structure"](str(root))
        native["filter_none_python"](structure)
        native["filter_out_test_files"](structure)
        output = native["show_project_structure"](structure)
    else:
        if args.path is None:
            parser.error("--path is required")
        path = (root / args.path).resolve()
        if not path.is_relative_to(root):
            parser.error("--path must remain inside the repository")
        content = path.read_text()
        if args.operation == "outline":
            classes, functions, _ = native["parse_python_file"](str(path), content)
            output = json.dumps(
                {
                    "classes": [
                        {
                            "name": item["name"],
                            "start_line": item["start_line"],
                            "end_line": item["end_line"],
                            "methods": [
                                {key: method[key] for key in ("name", "start_line", "end_line")}
                                for method in item["methods"]
                            ],
                        }
                        for item in classes
                    ],
                    "functions": [
                        {key: item[key] for key in ("name", "start_line", "end_line")}
                        for item in functions
                    ],
                }
            )
        elif args.operation == "context":
            end = args.end or len(content.splitlines())
            if not 1 <= args.start <= end <= len(content.splitlines()):
                parser.error("Invalid inclusive line interval")
            output = native["line_wrap_content"](content, [(args.start, end)], sticky_scroll=True)
        else:
            if not args.commands:
                parser.error("--commands is required")
            commands = json.loads(args.commands)
            if not isinstance(commands, list) or not commands:
                parser.error("--commands must be a non-empty JSON list")
            updated = native["parse_str_replace_edit_commands"](
                commands, content, [(1, len(content.splitlines()))]
            )
            if updated == content:
                parser.error("No edit applied")
            if path.suffix == ".py" and not native["check_syntax"](updated):
                parser.error("Native syntax check rejected the patch; file unchanged")
            path.write_text(updated)
            output = json.dumps(
                {"edited": str(path.relative_to(root)), "syntax_checked": path.suffix == ".py"}
            )
    limit = 16000
    print(
        output[:limit]
        + ("\n[Output clipped; narrow the requested scope.]" if len(output) > limit else "")
    )
