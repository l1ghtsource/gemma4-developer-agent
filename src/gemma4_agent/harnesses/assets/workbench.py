import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _repo_path(root: Path, value: str) -> Path:
    value = value.removeprefix("/workspace/")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(
            "Use a repository-relative source path; scratch files use the scratch action"
        )
    return path


def _protected(name: str) -> bool:
    path = Path(name)
    return bool(
        {"tests", "test"} & set(path.parts[:-1])
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
        or path.name in {"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"}
        or path.name.startswith("requirements")
    )


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL)


def _dirty(root: Path) -> list[str]:
    names = _git(root, "diff", "HEAD", "--name-only", "-z")
    names += _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    return sorted({x for x in names.decode().split("\0") if x})


def _guard_state(root: Path) -> tuple[Path, dict[str, Any]]:
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"gemma-workbench-{key}.json"
    if path.exists():
        return path, json.loads(path.read_text())
    originals = {}
    for name in _dirty(root):
        if _protected(name):
            file = _repo_path(root, name)
            originals[name] = file.read_bytes().hex() if file.is_file() else None
    state = {"originals": originals, "commands": {}, "calls": 0}
    path.write_text(json.dumps(state))
    return path, state


def _restore_protected(root: Path, state: dict[str, Any]) -> list[str]:
    """Preserve the initial scaffold, rather than restoring it to repository HEAD."""
    restored = []
    for name in _dirty(root):
        if not _protected(name):
            continue
        path = _repo_path(root, name)
        if name in state["originals"]:
            original = state["originals"][name]
            content = bytes.fromhex(original) if original is not None else None
        else:
            try:
                content = _git(root, "show", "HEAD:" + name)
            except subprocess.CalledProcessError:
                content = None
        current = path.read_bytes() if path.is_file() else None
        if current == content:
            continue
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        restored.append(name)
    return restored


def locate(root: Path, queries: list[str]) -> dict[str, Any]:
    terms = [q.casefold() for q in queries if q.strip()][:8]
    if not terms:
        raise ValueError("Supply explicit issue identifiers, path fragments or error strings")
    names = _git(root, "ls-files", "-z").decode().split("\0")
    ranked = []
    scanned = 0
    size = 0
    for name in names:
        if Path(name).suffix not in {".py", ".pyi", ".toml", ".md", ".rst", ".yaml", ".yml"}:
            continue
        try:
            path = _repo_path(root, name)
        except ValueError:
            continue
        if not path.is_file() or path.stat().st_size > 300_000:
            continue
        size += path.stat().st_size
        scanned += 1
        if size > 25_000_000 or scanned > 6000:
            break
        lines = path.read_text(errors="replace").splitlines()
        hits = [
            (i, line) for i, line in enumerate(lines, 1) if any(t in line.casefold() for t in terms)
        ]
        matched = sum(any(t in line.casefold() for _, line in hits) for t in terms)
        path_matches = sum(t in name.casefold() for t in terms)
        if not hits and not path_matches:
            continue
        score = matched * 8 + path_matches * 12 + min(len(hits), 5)
        if not _protected(name) and Path(name).suffix in {".py", ".pyi"}:
            score += 3
        ranked.append((score, name, lines, hits))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    matches = []
    for score, name, lines, hits in ranked[:6]:
        item: dict[str, Any] = {
            "path": name,
            "score": score,
            "hits": [{"line": i, "text": s[:180]} for i, s in hits[:4]],
        }
        if len(matches) < 2 and hits:
            start = max(1, hits[0][0] - 5)
            end = min(len(lines), start + 19)
            item["window"] = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))[:1600]
        matches.append(item)
    return {
        "scanned": scanned,
        "matches": matches,
        "note": "Matches are lexical evidence, not proof of the responsible file.",
    }


def open_source(root: Path, filename: str, location: str, count: int = 60) -> dict[str, Any]:
    path = _repo_path(root, filename)
    text = path.read_text()
    lines = text.splitlines()
    if location.isdigit():
        start = int(location)
    else:
        start = next((i for i, line in enumerate(lines, 1) if location in line), 0)
        if not start:
            return {
                "path": filename,
                "error": "Symbol not present; use locate with another explicit identifier.",
            }
        if path.suffix == ".py":
            try:
                definitions = [
                    n
                    for n in ast.walk(ast.parse(text))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n.name == location
                ]
                if definitions:
                    start = definitions[0].lineno
            except SyntaxError:
                pass
    if start < 1:
        raise ValueError("Start line must be positive")
    end = min(len(lines), start + min(max(count, 1), 80) - 1)
    return {
        "path": filename,
        "total_lines": len(lines),
        "content": "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))[:4500],
    }


def edit_source(root: Path, filename: str, old: str, new: str) -> dict[str, Any]:
    path = _repo_path(root, filename)
    name = str(path.relative_to(root.resolve()))
    if _protected(name):
        return {
            "changed": False,
            "error": "Protected test/build configuration. Put reproductions in scratch files; edit the implementation.",
        }
    text = path.read_text()
    matches = text.count(old) if old else 0
    if matches != 1:
        return {
            "changed": False,
            "matches": matches,
            "next": "Re-read the exact block with open. Use a smaller unique old string; do not guess whitespace.",
        }
    revised = text.replace(old, new, 1)
    if path.suffix == ".py":
        try:
            ast.parse(revised)
        except SyntaxError as error:
            return {
                "changed": False,
                "syntax_error": str(error),
                "next": "Correct indentation/quoting. No bytes were changed.",
            }
    path.write_text(revised)
    return {
        "changed": True,
        "path": name,
        "next": "Verify the literal issue scenario and its nearest boundary.",
    }


def create_source(root: Path, filename: str, content: str) -> dict[str, Any]:
    """Create requested implementation modules without overwriting an existing file."""
    path = _repo_path(root, filename)
    name = str(path.relative_to(root.resolve()))
    if _protected(name):
        return {"changed": False, "error": "Protected test/build configuration"}
    if path.exists():
        return {"changed": False, "error": "File exists; open it and use an exact edit"}
    if path.suffix == ".py":
        try:
            ast.parse(content)
        except SyntaxError as error:
            return {"changed": False, "syntax_error": str(error)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return {"changed": True, "path": name, "next": "Verify imports and the public interface"}


def execute(
    root: Path, command: str, state: dict[str, Any], *, reject_repeats: bool = True
) -> dict[str, Any]:
    key = hashlib.sha256(
        (command + _git(root, "diff", "HEAD").decode(errors="replace")).encode()
    ).hexdigest()
    repeated = state["commands"].get(key, 0)
    if repeated >= 2 and reject_repeats:
        return {
            "executed": False,
            "error": "Same command and source diff already ran twice. Reuse its evidence or change the hypothesis.",
        }
    state["commands"][key] = repeated + 1
    if root != Path("/workspace"):
        # Skill arguments bypass SubprocessManager's shell-path translation.
        translations = {"/workspace": str(root), "/tmp": tempfile.gettempdir()}
        preserved = {
            f"__WORKBENCH_PATH_{i}__": value for i, value in enumerate(translations.values())
        }
        for marker, value in preserved.items():
            command = command.replace(value, marker)
        for virtual, physical in translations.items():
            command = re.sub(
                r"(?<![\w.-])" + virtual + r"(?![\w.-])",
                lambda _, replacement=physical: replacement,
                command,
            )
        for marker, value in preserved.items():
            command = command.replace(marker, value)
    start = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(
            command,
            shell=True,
            executable="/bin/bash",
            cwd=root,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            import signal

            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        output = {}
        for name, stream in (("stdout", out), ("stderr", err)):
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 1800))
            output[name] = stream.read().decode(errors="replace")
    restored = _restore_protected(root, state)
    return {
        "exit_code": 124 if timed_out else process.returncode,
        "wall_s": round(time.monotonic() - start, 3),
        **output,
        "protected_files_restored": restored,
        "note": "A fixture/import/collection error is not evidence against the source patch. Do not reinstall packages or rewrite test configuration.",
    }


def review_source(root: Path) -> dict[str, Any]:
    files = _dirty(root)
    syntax = []
    for name in files:
        path = _repo_path(root, name)
        if path.is_file() and path.suffix == ".py":
            try:
                ast.parse(path.read_text())
            except (SyntaxError, UnicodeError) as error:
                syntax.append({"path": name, "error": str(error)})
    diff = _git(root, "diff", "HEAD", "--stat").decode()
    return {
        "changed_files": files,
        "syntax_errors": syntax,
        "diff_stat": diff[:2000],
        "notice": "Pre-existing conftest.py/pytest.ini are scaffold. Their presence is expected. After submit_patch status=ok, finish with a short final answer and no further tools.",
    }


def workbench_main(root: Path, argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    state_path, state = _guard_state(root)
    state["calls"] += 1
    try:
        if not args:
            raise ValueError("Actions: locate, open, edit, create, exec, scratch, review")
        action = args.pop(0)
        if action.startswith('"'):
            action = json.loads(action)
        if action in {"locate", "search"}:
            result = locate(root, args)
        elif action in {"open", "view"}:
            result = open_source(
                root,
                args[0],
                args[1] if len(args) > 1 else "1",
                int(args[2]) if len(args) > 2 else 60,
            )
        elif action in {"edit", "replace"}:
            result = edit_source(root, *args)
        elif action == "create":
            result = create_source(root, *args)
        elif action == "exec":
            result = execute(root, args[0], state)
        elif action == "scratch":
            filename, content = args
            filename = filename.removeprefix("/tmp/")
            scratch = Path(tempfile.gettempdir())
            if Path(filename).parent == scratch:
                filename = Path(filename).name
            if Path(filename).name != filename or filename in {"", ".", ".."}:
                raise ValueError("Scratch requires a simple filename, e.g. repro.py")
            path = scratch / filename
            path.write_text(content)
            result = {
                "path": "/tmp/" + filename,
                "next": f"Use exec to run python /tmp/{filename}.",
            }
        elif action == "review":
            result = review_source(root)
        else:
            raise ValueError(
                "Unknown action. Use locate, open, edit, create, exec, scratch or review."
            )
    except (OSError, ValueError, IndexError, TypeError, subprocess.SubprocessError) as error:
        result = {
            "error": str(error),
            "next": "Correct this call's arguments; do not repeat unchanged.",
        }
    state_path.write_text(json.dumps(state))
    print(json.dumps(result))


def replace_lines(
    root: Path, filename: str, start: int, end: int, observed_sha: str, replacement: str
) -> dict[str, Any]:
    """Replace an observed source range only if its file bytes still match the read."""
    path = _repo_path(root, filename)
    name = str(path.relative_to(root.resolve()))
    if _protected(name):
        return {"changed": False, "error": "Protected test/build configuration"}
    content = path.read_bytes()
    if len(observed_sha) != 12 or hashlib.sha256(content).hexdigest()[:12] != observed_sha:
        return {"changed": False, "error": "Stale file SHA; open the source again"}
    lines = content.decode().splitlines(keepends=True)
    if start < 1 or end < start or end > len(lines) or end - start >= 60:
        return {"changed": False, "error": "Use a valid observed range of at most 60 lines"}
    if replacement and not replacement.endswith("\n") and end < len(lines):
        return {"changed": False, "error": "End replacement lines with a newline"}
    revised = "".join(lines[: start - 1]) + replacement + "".join(lines[end:])
    if path.suffix == ".py":
        try:
            ast.parse(revised)
        except SyntaxError as error:
            return {"changed": False, "syntax_error": str(error)}
    path.write_text(revised)
    return {
        "changed": True,
        "path": name,
        "sha": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
    }


def command_workbench_main(root: Path, argv: list[str] | None = None) -> None:
    """Expose guarded actions through shell strings with plain source output."""
    args = list(sys.argv[1:] if argv is None else argv)
    state_path, state = _guard_state(root)
    try:
        action = args.pop(0)
        if action == "open":
            path = _repo_path(root, args[0])
            result = open_source(
                root,
                args[0],
                args[1] if len(args) > 1 else "1",
                int(args[2]) if len(args) > 2 else 40,
            )
            if "error" in result:
                raise ValueError(result["error"])
            print("FILE", args[0], "SHA", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
            print(result["content"])
        elif action == "locate":
            output = []
            for item in locate(root, args)["matches"]:
                output.extend(["FILE " + item["path"], item.get("window", "")])
                for hit in item["hits"]:
                    output.append(str(hit["line"]) + ": " + hit["text"])
            print("\n".join(output)[:4000] or "No literal matches; change the query.")
        elif action == "replace":
            result = replace_lines(
                root, args[0], int(args[1]), int(args[2]), args[3], sys.stdin.read()
            )
            print(json.dumps(result))
            if not result["changed"]:
                raise SystemExit(2)
        elif action == "create":
            result = create_source(root, args[0], sys.stdin.read())
            print(json.dumps(result))
            if not result["changed"]:
                raise SystemExit(2)
        elif action == "exec":
            # A corrected scratch reproducer can use the same command and source diff.
            result = execute(root, args[0], state, reject_repeats=False)
            print("EXIT", result["exit_code"])
            print(result["stdout"])
            print(result["stderr"])
            if result["protected_files_restored"]:
                print("RESTORED", ", ".join(result["protected_files_restored"]))
            if result["exit_code"]:
                raise SystemExit(result["exit_code"])
        elif action == "review":
            print(json.dumps(review_source(root)))
        else:
            raise ValueError("Actions: locate, open, replace, create, exec, review")
    except (OSError, ValueError, IndexError, TypeError, subprocess.SubprocessError) as error:
        print("ERROR:", error)
        raise SystemExit(2) from error
    finally:
        state_path.write_text(json.dumps(state))
