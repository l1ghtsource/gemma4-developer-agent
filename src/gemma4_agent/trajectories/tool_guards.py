import json
from pathlib import PurePosixPath
from typing import Any

from unidiff import PatchSet

from gemma4_agent.trajectories.paths import workspace_path


def protected_write_path(raw: Any) -> bool:
    """Apply public file-tool permissions without task labels or reference paths."""
    path = workspace_path(raw)
    if path is None:
        return True
    value = PurePosixPath(path)
    return (
        value.is_absolute()
        or not value.parts
        or any(part in {"test", "tests", ".git", ".."} for part in value.parts)
        or value.name.startswith("test_")
        or value.name.endswith("_test.py")
        or value.name
        in {"pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini", "conftest.py"}
        or value.name.startswith("requirements")
        or value.name in {"uv.lock", "poetry.lock", "Pipfile", "Pipfile.lock"}
    )


def denied_write(ctx: Any, raw: Any) -> dict[str, Any]:
    """Count a refused action through the actual SDK budget before returning its error."""
    budget_error = ctx.check_budget()
    if budget_error:
        return json.loads(budget_error)
    return {
        "status": "error",
        "error_type": "FileWriteProtected",
        "error_message": (
            f"File tools cannot modify protected test/configuration paths or external paths: {raw}. "
            "Leave existing tests unchanged. Create a separate check under /tmp with a literal "
            "run_command heredoc and execute the actual production behavior."
        ),
    }


def check_guard_ledger(ledger: list[dict[str, Any]]) -> None:
    """Recompute declared write denials from public paths and actual saved outcomes."""
    for row in ledger:
        if row["tool"] not in {"edit_file", "write_file"}:
            continue
        protected = protected_write_path(row["arguments"].get("filepath"))
        result = row["result"]
        if protected and (
            result.get("status") != "error"
            or result.get("error_type")
            not in {"FileWriteProtected", "BudgetExceeded", "TimeoutExceeded"}
            or row.get("origin") != "public_file_write_guard"
        ):
            raise ValueError("Protected file action did not execute the declared public guard")
        if not protected and result.get("error_type") == "FileWriteProtected":
            raise ValueError("Public file guard rejected an allowed source path")


def check_workspace_writes(patch: str) -> None:
    """Catch shell writes that would otherwise disappear from the SDK's filtered patch."""
    for file in PatchSet(patch):
        if protected_write_path(file.path):
            raise ValueError("PublicWriteViolation: protected workspace changed: " + file.path)
