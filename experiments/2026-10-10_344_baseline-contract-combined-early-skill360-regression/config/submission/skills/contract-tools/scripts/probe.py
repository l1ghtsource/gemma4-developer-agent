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
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PROBE_NOTICE = (
    "A generated check is a diagnostic, not the hidden verifier. Only normal Python imports "
    "of changed existing source files are compared. Direct file reads, native extensions, "
    "external services and dynamically loaded source are outside the baseline substitution. "
    "Both versions must import changed source. Check requirements and expected values independently."
)


def implementation_path(filename: str) -> bool:
    """Exclude protected tests/configuration and executor scaffolding from substitution."""
    path = Path(filename)
    return not (
        {"tests", "test"} & set(path.parts[:-1])
        or path.name.startswith(("test_", ".adk_exec_"))
        or path.name.endswith("_test.py")
        or path.name in {"conftest.py", "setup.py"}
    )


class VersionLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname: str, path: str, text: str, loaded: set[str]) -> None:
        super().__init__(fullname, path)
        self.text = text
        self.loaded = loaded

    def get_code(self, fullname: str) -> Any:
        return compile(self.text, self.path, "exec", dont_inherit=True)

    def exec_module(self, module: Any) -> None:
        self.loaded.add(self.path)
        super().exec_module(module)


class VersionFinder(importlib.abc.MetaPathFinder):
    def __init__(self, sources: dict[str, str], loaded: set[str]) -> None:
        self.sources = sources
        self.loaded = loaded

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader) and spec.origin:
            origin = str(Path(spec.origin).resolve())
            if origin in self.sources:
                spec.loader = VersionLoader(fullname, origin, self.sources[origin], self.loaded)
                return spec
        return None


def execute_version(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a probe in its own process; bypass pyc caches for substituted source."""
    root = Path(payload["root"])
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "src")]
    loaded: set[str] = set()
    finder = VersionFinder(payload["sources"], loaded)
    sys.meta_path.insert(0, finder)
    stream = io.StringIO()
    result: dict[str, Any] = {"exception_type": None, "exception_message": None}
    try:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            exec(
                compile(payload["script"], "<generated-behavior-check>", "exec"),
                {"__name__": "__main__", "__file__": "<generated-behavior-check>"},
            )
    except BaseException as error:
        result.update(exception_type=type(error).__name__, exception_message=str(error)[:1000])
    finally:
        sys.meta_path.remove(finder)
    result.update(output=stream.getvalue()[-2000:], loaded_changed_python=sorted(loaded))
    return result


def paired_import_probe(root: Path, script_path: Path, *, timeout: float = 10) -> dict[str, Any]:
    """Compare assertions using base/current import bytes without replacing workspace files."""
    root = root.resolve()
    script_path = script_path.resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    if not (script_path.is_relative_to(root) or script_path.is_relative_to(temp_root)):
        raise ValueError("Probe script must be in the sandbox workspace or temporary directory")
    if script_path.suffix != ".py" or script_path.stat().st_size > 8000:
        raise ValueError("Supply a Python probe of at most 8000 bytes")
    return paired_import_check(root, script_path.read_text(), timeout=timeout)


def paired_import_check(root: Path, script: str, *, timeout: float = 10) -> dict[str, Any]:
    """Run inline assertions without shared scratch filenames or source restoration."""
    root = root.resolve()
    if not 0 < timeout <= 10:
        raise ValueError("Each probe version has a positive timeout of at most 10 seconds")
    if len(script.encode()) > 8000:
        raise ValueError("Supply a Python probe of at most 8000 bytes")
    if not any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(script))):
        raise ValueError("Probe needs an explicit behavior assertion, not print-only output")
    changed_paths = subprocess.check_output(
        ["git", "diff", "HEAD", "--name-only", "--", "*.py"],
        cwd=root,
        text=True,
        timeout=5,
    ).splitlines()
    changed = [name for name in changed_paths if implementation_path(name)]
    if not 1 <= len(changed) <= 8:
        return {
            "status": "unsupported",
            "reason": "Requires one to eight changed tracked Python files",
            "notice": PROBE_NOTICE,
        }
    base: dict[str, str] = {}
    current: dict[str, str] = {}
    fingerprints = {}
    for filename in changed:
        path = (root / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 500_000:
            return {
                "status": "unsupported",
                "reason": "Deleted, escaped or oversized source",
                "notice": PROBE_NOTICE,
            }
        old = subprocess.run(
            ["git", "show", "HEAD:" + filename], cwd=root, capture_output=True, text=True, timeout=5
        )
        if old.returncode:
            return {
                "status": "unsupported",
                "reason": "Added files have no baseline import bytes",
                "notice": PROBE_NOTICE,
            }
        key = str(path)
        base[key] = old.stdout
        current[key] = path.read_text()
        fingerprints[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    observations = {}
    with tempfile.TemporaryDirectory(prefix="gemma-import-probe-") as directory:
        for version, sources in (("base", base), ("patched", current)):
            payload = Path(directory) / "input.json"
            output = Path(directory) / "output.json"
            output.unlink(missing_ok=True)
            payload.write_text(
                json.dumps({"root": str(root), "sources": sources, "script": script})
            )
            try:
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(payload),
                        str(output),
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                observation = (
                    json.loads(output.read_text())
                    if output.exists()
                    else {
                        "exception_type": "WorkerError",
                        "exception_message": completed.stderr[-1000:],
                        "loaded_changed_python": [],
                    }
                )
            except subprocess.TimeoutExpired:
                observation = {
                    "exception_type": "Timeout",
                    "exception_message": "Probe exceeded its cap",
                    "loaded_changed_python": [],
                }
            observations[version] = observation
    mutated = any(
        not Path(key).exists() or hashlib.sha256(Path(key).read_bytes()).hexdigest() != digest
        for key, digest in fingerprints.items()
    )
    observed = bool(observations["base"]["loaded_changed_python"]) and bool(
        observations["patched"]["loaded_changed_python"]
    )
    transition = (
        observations["base"]["exception_type"] == "AssertionError"
        and observations["patched"]["exception_type"] is None
        and observed
        and not mutated
    )
    return {
        "status": "observed_assertion_transition" if transition else "inconclusive",
        "base": observations["base"],
        "patched": observations["patched"],
        "changed_source_mutated_by_probe": mutated,
        "notice": PROBE_NOTICE,
    }


def main(root: Path) -> None:
    parser = argparse.ArgumentParser(
        description="Bounded base/current Python import behavior diagnostic."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--script", type=Path, help="Existing short assertion script")
    inputs.add_argument("--code", help="Short assertion code with actual Python newlines")
    args = parser.parse_args()
    try:
        report = (
            paired_import_check(root, args.code)
            if args.code is not None
            else paired_import_probe(root, args.script)
        )
    except (OSError, ValueError, SyntaxError, subprocess.TimeoutExpired) as error:
        report = {"status": "error", "error": str(error)[:500], "notice": PROBE_NOTICE}
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    result = execute_version(json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False))
    sys.exit(0)

if __name__ == "__main__":
    main(_workspace_root())
