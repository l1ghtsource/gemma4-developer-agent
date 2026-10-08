from pathlib import Path


def _workspace_root() -> Path:
    """Find only the current sandbox's workspace, independent of skill dispatch cwd."""
    standard = Path("/workspace")
    if standard.is_dir():
        return standard
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "workspace"
        if candidate.is_dir():
            return candidate
    raise ValueError("The skill script has no sandbox workspace")


def _workspace_argument(value: str) -> str:
    """Translate a Docker workspace filename when the evaluator uses a subprocess."""
    if value == "/workspace" or value.startswith("/workspace/"):
        root = _workspace_root()
        path = (root / value.removeprefix("/workspace").lstrip("/")).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Workspace filename escapes the repository")
        return str(path)
    return value

import ast
import os

def parse_python_file(file_path, file_content=None):
    """Parse a Python file to extract class and function definitions with their line numbers.
    :param file_path: Path to the Python file.
    :return: Class names, function names, and file contents
    """
    if file_content is None:
        try:
            with open(file_path, "r") as file:
                file_content = file.read()
                parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            print(f"Error in file {file_path}: {e}")
            return [], [], ""
    else:
        try:
            parsed_data = ast.parse(file_content)
        except Exception as e:  # Catch all types of exceptions
            print(f"Error in file {file_path}: {e}")
            return [], [], ""

    class_info = []
    function_names = []
    class_methods = set()

    for node in ast.walk(parsed_data):
        if isinstance(node, ast.ClassDef):
            methods = []
            for n in node.body:
                if isinstance(n, ast.FunctionDef):
                    methods.append(
                        {
                            "name": n.name,
                            "start_line": n.lineno,
                            "end_line": n.end_lineno,
                            "text": file_content.splitlines()[
                                n.lineno - 1 : n.end_lineno
                            ],
                        }
                    )
                    class_methods.add(n.name)
            class_info.append(
                {
                    "name": node.name,
                    "start_line": node.lineno,
                    "end_line": node.end_lineno,
                    "text": file_content.splitlines()[
                        node.lineno - 1 : node.end_lineno
                    ],
                    "methods": methods,
                }
            )
        elif isinstance(node, ast.FunctionDef) and not isinstance(
            node, ast.AsyncFunctionDef
        ):
            if node.name not in class_methods:
                function_names.append(
                    {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": file_content.splitlines()[
                            node.lineno - 1 : node.end_lineno
                        ],
                    }
                )

    return class_info, function_names, file_content.splitlines()

def create_structure(directory_path):
    """Create the structure of the repository directory by parsing Python files.
    :param directory_path: Path to the repository directory.
    :return: A dictionary representing the structure.
    """
    structure = {}

    for root, _, files in os.walk(directory_path):
        repo_name = os.path.basename(directory_path)
        relative_root = os.path.relpath(root, directory_path)
        if relative_root == ".":
            relative_root = repo_name
        curr_struct = structure
        for part in relative_root.split(os.sep):
            if part not in curr_struct:
                curr_struct[part] = {}
            curr_struct = curr_struct[part]
        for file_name in files:
            if file_name.endswith(".py"):
                file_path = os.path.join(root, file_name)
                class_info, function_names, file_lines = parse_python_file(file_path)
                curr_struct[file_name] = {
                    "classes": class_info,
                    "functions": function_names,
                    "text": file_lines,
                }
            else:
                curr_struct[file_name] = {}

    return structure

def line_wrap_content(
    content: str,
    context_intervals=None,
    add_space=False,
    no_line_number=False,
    sticky_scroll=False,
):
    """add n| to each line, where n increases"""

    def is_scope(line):
        # TODO: this might not be precise, can improve with syntax parsing
        return line.startswith("class ") or line.strip().startswith("def ")

    lines = content.split("\n")
    new_lines = []
    if context_intervals is None or context_intervals == []:
        context_intervals = [(0, len(lines))]

    prev_scopes = []
    line_format = "{line}"
    if not no_line_number:
        line_format = (
            "{line_number}|{line}" if not add_space else "{line_number}| {line} "
        )
    for interval in context_intervals:
        min_line, max_line = interval

        if min_line != 0:
            new_lines.append("...")

        scopes = []
        for i, line in enumerate(lines):
            if sticky_scroll:
                # add current line to scope if necessary
                if is_scope(line):
                    indent_level = len(line) - len(line.lstrip())
                    while scopes and scopes[-1]["indent_level"] >= indent_level:
                        scopes.pop()
                    scopes.append(
                        {"line": line, "line_number": i, "indent_level": indent_level}
                    )

            if min_line != -1 and i < min_line - 1:
                continue
            if sticky_scroll and i == min_line - 1:
                # add scope lines
                last_scope_line = None
                for j, scope_line in enumerate(scopes):
                    # don't repeat previous scopes
                    if (
                        len(prev_scopes) > j
                        and prev_scopes[j]["line_number"] == scope_line["line_number"]
                    ):
                        continue
                    # don't repeat current line
                    if i == scope_line["line_number"]:
                        continue
                    new_lines.append(
                        line_format.format(
                            line_number=scope_line["line_number"] + 1,
                            line=scope_line["line"],
                        )
                    )
                    last_scope_line = scope_line["line_number"]
                if last_scope_line is not None and last_scope_line < i - 1:
                    new_lines.append("...")

            new_lines.append(line_format.format(line_number=i + 1, line=line))
            if max_line != -1 and i >= max_line - 1:
                break
        prev_scopes = scopes

    if max_line != len(lines):
        new_lines.append("...")

    return "\n".join(new_lines)

def show_project_structure(structure, spacing=0) -> str:
    """pprint the project structure"""

    pp_string = ""

    for key, value in structure.items():
        if "." in key and ".py" not in key:
            continue  # skip none python files
        if "." in key:
            pp_string += " " * spacing + str(key) + "\n"
        else:
            pp_string += " " * spacing + str(key) + "/" + "\n"
        if "classes" not in value:
            pp_string += show_project_structure(value, spacing + 4)

    return pp_string

def filter_out_test_files(structure):
    """filter out test files from the project structure"""
    for key, value in list(structure.items()):
        if key.startswith("test"):
            del structure[key]
        elif isinstance(value, dict):
            filter_out_test_files(value)

def filter_none_python(structure):
    for key, value in list(structure.items()):
        if (
            not "functions" in value.keys()
            and not "classes" in value.keys()
            and not "text" in value.keys()
        ) or not len(value.keys()) == 3:
            filter_none_python(value)

            if structure[key] == {}:
                del structure[key]
        else:
            if not key.endswith(".py"):
                del structure[key]

def check_syntax(code):
    if not isinstance(code, list):
        code = [code]

    for c in code:
        if (
            not c.strip()
        ):  # Check for cases where the model didn't return a python block
            return False
        try:
            ast.parse(c)
        except SyntaxError as e:
            return False
    return True

def parse_str_replace_edit_commands(
    commands, content, file_loc_intervals: list[tuple[int, int]]
):
    """
    Original implementation: https://github.com/anthropics/anthropic-quickstarts/blob/main/computer-use-demo/computer_use_demo/tools/edit.py
    """
    # let's first make sure the intervals are sorted
    file_loc_intervals.sort()
    replaced = False
    # apply the edits from the end of file to the beginning of file
    # this is to make sure context is correct
    for interval in file_loc_intervals[::-1]:
        start, end = interval
        start = max(start - 1, 0)
        # intervals are 1-indexed

        context_segment = "\n".join(content.splitlines()[start:end])
        context_segment = "\n" + context_segment + "\n"

        # since we want to replace the original context, let's first check for all edits.
        can_apply = []
        for subcommand in commands:

            if subcommand["command"] == "str_replace":
                original, replace = subcommand["old_str"], subcommand["new_str"]

                if original in context_segment:
                    can_apply.append(subcommand)

            elif subcommand["command"] == "insert":
                insert_line = subcommand["insert_line"]
                # TODO check this
                if insert_line > start and insert_line <= end:
                    can_apply.append(subcommand)

        # apply edits backwards
        for subcommand in can_apply[::-1]:

            if subcommand["command"] == "str_replace":
                original, replace = subcommand["old_str"], subcommand["new_str"]

                if (
                    original in context_segment
                ):  # This may not be true after some previously applied edits
                    context_segment = context_segment.replace(original, replace)
                    replaced = True

            elif subcommand["command"] == "insert":
                insert_line = subcommand["insert_line"]
                replace = subcommand["new_str"]
                # TODO check this
                if insert_line > start and insert_line <= end:

                    if insert_line != start - 1:
                        replace = "\n" + replace
                    if insert_line != end:
                        replace = replace + "\n"
                    context_segment = (
                        "\n".join(
                            context_segment.splitlines()[: insert_line - start + 1]
                        )
                        + replace
                        + "\n".join(
                            context_segment.splitlines()[insert_line - start + 1 :]
                        )
                    )
                    context_segment = context_segment + "\n"
                    replaced = True

        # reassembly
        content = (
            "\n".join(content.splitlines()[:start])
            + context_segment
            + "\n".join(content.splitlines()[end:])
        )

    if not replaced:
        print("not replaced")

    return content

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
    parser.add_argument("--root", type=Path, default=_workspace_root())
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
        path = (root / Path(_workspace_argument(str(args.path)))).resolve()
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



from collections.abc import Callable
from typing import Any
def include_async_definitions(original: Callable[..., Any]) -> Callable[..., Any]:
    """Augment upstream AST metadata without changing synchronous definitions or source lines."""

    def parse(file_path: str, file_content: str | None = None) -> Any:
        classes, functions, lines = original(file_path, file_content)
        if not lines:
            return classes, functions, lines
        code = file_content if file_content is not None else Path(file_path).read_text()
        nodes = list(ast.walk(ast.parse(code)))
        methods: set[int] = set()
        for node in nodes:
            if not isinstance(node, ast.ClassDef):
                continue
            entry = next(c for c in classes if c["start_line"] == node.lineno)
            for child in node.body:
                if isinstance(child, ast.AsyncFunctionDef):
                    entry["methods"].append(definition(child, lines))
                    methods.add(child.lineno)
            entry["methods"].sort(key=lambda method: method["start_line"])
        for node in nodes:
            if isinstance(node, ast.AsyncFunctionDef) and node.lineno not in methods:
                functions.append(definition(node, lines))
        functions.sort(key=lambda function: function["start_line"])
        return classes, functions, lines

    return parse

def definition(node: ast.AsyncFunctionDef, lines: list[str]) -> dict[str, Any]:
    return {
        "name": node.name,
        "start_line": node.lineno,
        "end_line": node.end_lineno,
        "text": lines[node.lineno - 1 : node.end_lineno],
    }
parse_python_file = include_async_definitions(parse_python_file)

if __name__ == '__main__':
    main({'parse_python_file': parse_python_file, 'create_structure': create_structure, 'line_wrap_content': line_wrap_content, 'show_project_structure': show_project_structure, 'filter_out_test_files': filter_out_test_files, 'filter_none_python': filter_none_python, 'check_syntax': check_syntax, 'parse_str_replace_edit_commands': parse_str_replace_edit_commands}, read_only=False)
