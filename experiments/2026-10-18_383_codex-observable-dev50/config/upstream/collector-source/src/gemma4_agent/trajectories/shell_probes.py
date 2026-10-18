import ast
import re
import shlex
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProbeSource:
    content: str
    dependencies: frozenset[int]


HEREDOC = re.compile(
    r"^(?:cd /workspace\s*&&\s*)?"
    r"(?P<head>cat\s*>\s*(?P<path>/tmp/[\w./-]+\.py)|python(?:3)?\s+-)"
    r"\s*<<\s*(?P<quote>['\"])(?P<delimiter>\w+)(?P=quote)\s*$"
)


def has_assertion(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


def literal_script_update(body: str, scripts: dict[str, ProbeSource], index: int) -> bool:
    """Interpret only literal read/replace/write statements; never execute supplied Python."""
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return False
    values: dict[str, str] = {}
    reads: dict[str, frozenset[int]] = {}
    pending: dict[str, ProbeSource] = {}

    def value(node: ast.expr) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "read" and not node.args and not node.keywords:
                path = opened_path(node.func.value, "r")
                source = scripts[path]
                reads[path] = source.dependencies
                return source.content
            if node.func.attr == "replace" and len(node.args) == 2 and not node.keywords:
                return value(node.func.value).replace(value(node.args[0]), value(node.args[1]))
        raise ValueError("Unsupported script expression")

    def opened_path(node: ast.expr, mode: str) -> str:
        if (
            not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Name)
            or node.func.id != "open"
            or node.keywords
            or len(node.args) not in {1, 2}
            or (value(node.args[1]) if len(node.args) == 2 else "r") != mode
        ):
            raise ValueError("Unsupported script file operation")
        path = value(node.args[0])
        if not re.fullmatch(r"/tmp/[\w./-]+\.py", path) or ".." in path.split("/"):
            raise ValueError("Script update is outside the literal temporary protocol")
        return path

    try:
        for statement in tree.body:
            if isinstance(statement, ast.Import) and all(
                name.name == "re" and name.asname is None for name in statement.names
            ):
                continue
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                values[statement.targets[0].id] = value(statement.value)
            elif (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and statement.value.func.attr == "write"
                and len(statement.value.args) == 1
                and not statement.value.keywords
            ):
                path = opened_path(statement.value.func.value, "w")
                dependencies = frozenset({index}).union(*reads.values())
                pending[path] = ProbeSource(value(statement.value.args[0]), dependencies)
            else:
                return False
    except (ValueError, KeyError):
        return False
    scripts.update(pending)
    return bool(pending)


def may_write_script(command: str) -> bool:
    """Invalidate unmodelled mutations rather than treating old assertions as current."""
    return bool(
        re.search(
            r"(?:\b(?:rm|mv|cp|tee)\b|\bsed\s+-i|>+\s*(?:/tmp/|\$)|"
            r"\.write|\bopen\(.*['\"](?:w|a))",
            command,
        )
    )


def command_probe_dependencies(
    command: str, scripts: dict[str, ProbeSource], index: int
) -> set[int] | None:
    """Follow a bounded literal shell protocol in order, including genuine failed probes."""
    lines = command.splitlines()
    dependencies: set[int] | None = None
    position = 0
    while position < len(lines):
        line = lines[position].strip()
        match = HEREDOC.fullmatch(line)
        if match:
            ending = next(
                (i for i in range(position + 1, len(lines)) if lines[i] == match["delimiter"]),
                None,
            )
            if ending is None:
                scripts.clear()
                return dependencies
            body = "\n".join(lines[position + 1 : ending]) + "\n"
            path = match["path"]
            if path and ".." not in path.split("/"):
                scripts[path] = ProbeSource(body, frozenset({index}))
            elif not path:
                if has_assertion(body):
                    dependencies = dependencies or set()
                if may_write_script(body) and not literal_script_update(body, scripts, index):
                    scripts.clear()
            position = ending + 1
            continue
        while True:
            try:
                tokens = shlex.split(line)
                break
            except ValueError:
                # Consume a complete quoted shell string; embedded lines are not commands.
                position += 1
                if position >= len(lines):
                    scripts.clear()
                    return dependencies
                line += "\n" + lines[position]
        if tokens[:3] == ["cd", "/workspace", "&&"]:
            tokens = tokens[3:]
        if tokens[:1] in [["if"], ["for"], ["while"], ["case"], ["("], ["{"]]:
            scripts.clear()
            return dependencies
        if tokens[:1] in [["python"], ["python3"]] and len(tokens) >= 2:
            if tokens[1] == "-c" and len(tokens) >= 3:
                body = tokens[2]
                if has_assertion(body):
                    dependencies = dependencies or set()
                if may_write_script(body) and not literal_script_update(body, scripts, index):
                    scripts.clear()
                position += 1
                continue
            path = tokens[1].removeprefix("/workspace/")
            source = scripts.get(path)
            if source and has_assertion(source.content):
                dependencies = (dependencies or set()) | set(source.dependencies)
        if may_write_script(line):
            scripts.clear()
        position += 1
    return dependencies


def shell_setup_observed(row: dict[str, Any]) -> bool:
    """Keep original temporary setup actions; replay still checks their actual effects."""
    if row["tool"] != "run_command":
        return False
    command = row["arguments"].get("command", "")
    return bool(
        re.search(r"\bmktemp\b", command) or ("/tmp/" in command and may_write_script(command))
    )


def probe_dependencies(ledger: list[dict[str, Any]]) -> dict[int, set[int]]:
    """Bind checks to earlier literal script creation/update, without future evidence."""
    scripts: dict[str, ProbeSource] = {}
    checks = {}
    for index, row in enumerate(ledger):
        if row["tool"] == "run_command":
            if "timeout" in row["result"].get("error_type", "").lower():
                scripts.clear()
                continue
            dependencies = command_probe_dependencies(row["arguments"]["command"], scripts, index)
            if dependencies is not None:
                checks[index] = dependencies
            continue
        if row["result"].get("status") != "ok":
            continue
        args = row["arguments"]
        path = args.get("filepath", "").removeprefix("/workspace/")
        if row["tool"] == "write_file" and isinstance(args.get("content"), str):
            scripts[path] = ProbeSource(args["content"], frozenset({index}))
        elif row["tool"] == "edit_file" and path in scripts:
            source = scripts[path]
            scripts[path] = ProbeSource(
                source.content.replace(args["old_string"], args["new_string"]),
                source.dependencies | {index},
            )
    return checks
