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

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

type Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def source_path(root: Path, filename: str) -> Path:
    """Resolve a source site without following repository symlinks outside the sandbox."""
    root = root.resolve()
    path = (root / filename.removeprefix("/workspace/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source path escapes the repository")
    if path.suffix != ".py" or not path.is_file() or path.stat().st_size > 500_000:
        raise ValueError("Inspect a Python source file of at most 500000 bytes")
    return path


def named_definitions(tree: ast.AST) -> list[tuple[str, Definition]]:
    """Keep class/nested qualification and asynchronous definitions in source order."""
    found: list[tuple[str, Definition]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        name = prefix
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            name = prefix + node.name
            found.append((name, node))
            name += "."
        for child in ast.iter_child_nodes(node):
            visit(child, name)

    visit(tree, "")
    return found


def source_window(lines: list[str], line: int, *, width: int = 14) -> str:
    start = max(1, line - 2)
    return "\n".join(
        f"{n}: {lines[n - 1][:200]}" for n in range(start, min(len(lines), start + width - 1) + 1)
    )


def site_kind(line: str) -> str:
    if re.match(r"\s*(from\s+\S+\s+import|import\s)", line):
        return "import_or_export"
    if "__all__" in line:
        return "export"
    if re.match(r"\s*(async\s+)?def\s|\s*class\s", line):
        return "definition"
    return "possible_use"


def contract_context(root: Path, filename: str, location: str) -> dict[str, Any]:
    """Return one source contract and bounded lexical use sites, without graph claims."""
    root = root.resolve()
    path = source_path(root, filename)
    text = path.read_text()
    lines = text.splitlines()
    definitions = named_definitions(ast.parse(text))
    if location.isdecimal():
        line = int(location)
        if not 1 <= line <= len(lines):
            raise ValueError("Line is outside the file")
        choices = [
            (name, node)
            for name, node in definitions
            if node.lineno <= line <= (node.end_lineno or node.lineno)
        ]
        choices.sort(key=lambda item: (item[1].end_lineno or 0) - item[1].lineno)
    else:
        line = 1
        choices = [
            (name, node)
            for name, node in definitions
            if name == location or name.rsplit(".", 1)[-1] == location
        ]
        if len(choices) > 1:
            exact = [item for item in choices if item[0] == location]
            choices = exact or choices
    if len(choices) != 1 and not location.isdecimal():
        return {
            "error": "Symbol is missing or ambiguous",
            "candidates": [n for n, _ in choices][:8],
        }
    if not choices:
        return {
            "path": str(path.relative_to(root)),
            "source": source_window(lines, line),
            "notice": "No enclosing definition at this line; use a symbol or its definition line.",
        }
    name, node = choices[0]
    symbol = name.rsplit(".", 1)[-1]
    if not location.isdecimal():
        line = node.lineno
    definition: dict[str, Any] = {
        "name": name,
        "line": node.lineno,
        "end_line": node.end_lineno,
        "kind": type(node).__name__,
        "decorators": [ast.unparse(d)[:160] for d in node.decorator_list][:4],
    }
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        definition["signature"] = ast.unparse(node.args)[:800]
        definition["returns"] = ast.unparse(node.returns)[:160] if node.returns else None
    command = ["git", "grep", "-n", "-I", "-w", "-e", symbol, "--", "*.py"]
    matches = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=8)
    if matches.returncode not in {0, 1}:
        raise ValueError("Tracked source lookup failed: " + matches.stderr[:200])
    hits: list[dict[str, Any]] = []
    for raw in matches.stdout.splitlines():
        hit = re.match(r"^(.+?):(\d+):(.*)$", raw)
        if not hit:
            continue
        hit_path, number, content = hit.groups()
        try:
            source_path(root, hit_path)
        except ValueError:
            continue
        if hit_path == str(path.relative_to(root)) and int(number) == node.lineno:
            continue
        hits.append(
            {
                "path": hit_path,
                "line": int(number),
                "kind": site_kind(content),
                "text": content[:180],
            }
        )
    parent = path.relative_to(root).parent
    hits.sort(
        key=lambda h: (
            h["kind"] == "definition",
            Path(h["path"]).parent != parent,
            h["kind"] not in {"export", "import_or_export"},
            h["path"],
            h["line"],
        )
    )
    # Avoid spending the entire response on one file's repeated use of the name.
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for hit in hits:
        count = counts.get(hit["path"], 0)
        if count < 2:
            selected.append(hit)
            counts[hit["path"]] = count + 1
        if len(selected) == 8:
            break
    return {
        "path": str(path.relative_to(root)),
        "definition": definition,
        "definition_source": source_window(lines, node.lineno),
        "focus_source": source_window(lines, line) if line != node.lineno else None,
        "use_sites": selected,
        "total_literal_use_sites": len(hits),
        "omitted_use_sites": len(hits) - len(selected),
        "limitations": "Lexical same-name candidates, not resolved call edges. Imported aliases, dynamic calls and separate loaded defaults may be missing. Inspect the relevant caller before trusting a match. No matches does not establish no callers.",
    }


def main(root: Path) -> None:
    parser = argparse.ArgumentParser(
        description="Bounded Python contract and possible caller context."
    )
    parser.add_argument("path")
    parser.add_argument("location", help="Qualified symbol name or source line")
    args = parser.parse_args()
    try:
        result = contract_context(root, args.path, args.location)
    except (OSError, ValueError, SyntaxError, subprocess.TimeoutExpired) as error:
        result = {"error": str(error)[:500]}
    print(json.dumps(result, ensure_ascii=False))

if __name__ == "__main__":
    main(_workspace_root())
