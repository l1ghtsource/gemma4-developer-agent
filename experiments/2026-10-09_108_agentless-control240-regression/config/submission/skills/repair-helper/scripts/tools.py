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
import difflib
import json
import subprocess
from pathlib import Path
from typing import Any


def repository_path(root: Path, value: str) -> Path:
    relative = value.removeprefix("/workspace/")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes repository")
    return path


def search(root: Path, terms: list[str]) -> dict[str, Any]:
    """Return bounded lexical matches from tracked code, without a learned index."""
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    queries = [term.casefold() for term in terms if term.strip()][:8]
    if not queries:
        raise ValueError("Supply at least one specific issue identifier")
    ranked: list[dict[str, Any]] = []
    scanned = total = 0
    for name in sorted(names):
        if Path(name).suffix not in {".py", ".toml", ".yaml", ".yml", ".md", ".rst"}:
            continue
        path = repository_path(root, name)
        if not path.is_file() or path.stat().st_size > 250_000:
            continue
        total += path.stat().st_size
        if total > 16_000_000 or scanned >= 5000:
            break
        scanned += 1
        text = path.read_text(errors="replace")
        hits = [
            {"line": n, "text": line[:180]}
            for n, line in enumerate(text.splitlines(), 1)
            if any(q in line.casefold() for q in queries)
        ]
        score = sum(q in name.casefold() for q in queries) * 4 + min(len(hits), 20)
        if score:
            ranked.append({"path": name, "score": score, "hits": hits[:2]})
    ranked.sort(key=lambda item: (-item["score"], item["path"]))
    return {"files_scanned": scanned, "matches": ranked[:6]}


def view(root: Path, filename: str, start: int, end: int) -> dict[str, Any]:
    path = repository_path(root, filename)
    lines = path.read_text().splitlines()
    if start < 1 or end < start:
        raise ValueError("Use a positive ordered line interval")
    stop = min(end, start + 59, len(lines))
    return {
        "path": str(path.relative_to(root.resolve())),
        "total_lines": len(lines),
        "excerpt": "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, stop + 1))[:3500],
    }


def replace(root: Path, filename: str, old: str, new: str) -> dict[str, Any]:
    """Apply a unique exact match; fuzzy suggestions never mutate a file."""
    path = repository_path(root, filename)
    text = path.read_text()
    count = text.count(old) if old else 0
    if count != 1:
        width = max(1, len(old.splitlines()))
        lines = text.splitlines()
        candidates = sorted(
            (
                (
                    difflib.SequenceMatcher(
                        None, old.strip(), "\n".join(lines[i : i + width]).strip()
                    ).ratio(),
                    i + 1,
                )
                for i in range(len(lines))
            ),
            reverse=True,
        )[:3]
        return {
            "changed": False,
            "exact_matches": count,
            "candidate_lines": [
                {"line": line, "similarity": round(score, 3)} for score, line in candidates
            ],
            "next_action": "Read the indicated lines, then retry with one exact old string.",
        }
    revised = text.replace(old, new, 1)
    if path.suffix == ".py":
        try:
            ast.parse(revised)
        except SyntaxError as error:
            return {"changed": False, "syntax_error": str(error)}
    path.write_text(revised)
    return {"changed": True, "path": str(path.relative_to(root.resolve()))}


def review(root: Path) -> dict[str, Any]:
    paths = subprocess.check_output(
        ["git", "diff", "HEAD", "--name-only"], cwd=root, text=True
    ).splitlines()
    check = subprocess.run(
        ["git", "diff", "HEAD", "--check"], cwd=root, capture_output=True, text=True
    )
    errors = []
    for name in paths:
        path = repository_path(root, name)
        if path.is_file() and path.suffix == ".py":
            try:
                ast.parse(path.read_text())
            except SyntaxError as error:
                errors.append({"path": name, "error": str(error)})
    return {
        "changed_files": paths,
        "syntax_errors": errors,
        "diff_check_exit_code": check.returncode,
        "diff_check_output": (check.stdout + check.stderr)[:2000],
        "notice": "Root conftest.py/pytest.ini may be pre-existing harness scaffolding; do not remove or edit them. This check does not execute tests.",
    }


def main(root: Path) -> None:
    parser = argparse.ArgumentParser(
        description="Bounded repository search, reads, exact edits and syntax review."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    find = sub.add_parser("search")
    find.add_argument("terms", nargs="+")
    read = sub.add_parser("view")
    read.add_argument("path")
    read.add_argument("start", type=int)
    read.add_argument("end", type=int)
    edit = sub.add_parser("replace")
    edit.add_argument("path")
    edit.add_argument("old")
    edit.add_argument("new")
    sub.add_parser("review")
    args = parser.parse_args()
    try:
        if args.action == "search":
            result = search(root, args.terms)
        elif args.action == "view":
            result = view(root, args.path, args.start, args.end)
        elif args.action == "replace":
            result = replace(root, args.path, args.old, args.new)
        else:
            result = review(root)
    except (OSError, ValueError) as error:
        result = {"error": str(error)}
    print(json.dumps(result))

if __name__ == "__main__":
    main(_workspace_root())
