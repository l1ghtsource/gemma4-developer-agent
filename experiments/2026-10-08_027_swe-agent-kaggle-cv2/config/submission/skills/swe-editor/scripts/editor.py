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

import os
import subprocess
import sys
from pathlib import Path

assets = Path(__file__).resolve().parents[1] / 'assets'
environment = os.environ.copy()
environment['PYTHONPATH'] = str(assets)
environment['SWE_AGENT_ENV_FILE'] = '/tmp/swe_editor_registry.json'
environment['USE_FILEMAP'] = 'true'
environment['USE_LINTER'] = 'false'
arguments = sys.argv[1:]
if len(arguments) > 1:
    arguments[1] = _workspace_argument(arguments[1])
result = subprocess.run([sys.executable, str(assets / 'editor_native.py'), *arguments], cwd=str(_workspace_root()), env=environment, capture_output=True, text=True)
sys.stdout.write(result.stdout)
sys.stderr.write(result.stderr)
sys.exit(result.returncode)
