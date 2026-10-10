import json
from typing import Any

# Tool results as swegemma 0.2.11 serializes them (shapes collected from pilot rollouts).


def ok(**fields: Any) -> str:
    return json.dumps({"status": "ok", **fields})


def error(error_type: str, message: str, **fields: Any) -> str:
    return json.dumps(
        {"status": "error", "error_type": error_type, "error_message": message, **fields}
    )


def command_ok(stdout: str = "", stderr: str = "") -> str:
    return ok(stdout=stdout, stderr=stderr, exit_code=0)


def command_failed(exit_code: int = 1, stdout: str = "", stderr: str = "") -> str:
    return error(
        "CommandError",
        stderr or stdout,
        details={"stdout": stdout, "stderr": stderr, "exit_code": exit_code},
    )


def read_ok(filepath: str, content: str) -> str:
    return ok(filepath=filepath, content=content)


def edit_ok(filepath: str, diff: str = "") -> str:
    return ok(filepath=filepath, occurrences=1, strategy="exact", diff=diff)


def write_ok(filepath: str, size: int = 10) -> str:
    return ok(filepath=filepath, size=size)


def submit_ok(patch_size: int = 100, files_changed: int = 1) -> str:
    return ok(patch_size=patch_size, files_changed=files_changed)


def argument_error(tool: str, missing: str) -> str:
    return json.dumps(
        {
            "error": f"Invoking `{tool}()` failed as the following mandatory input parameters "
            f"are not present:\n{missing}\nYou could retry calling this tool, but it is "
            "IMPORTANT for you to provide all the mandatory parameters."
        }
    )


COMMAND_TIMEOUT = error("TimeoutExceeded", "Command timed out after 60 seconds")
SESSION_TIMEOUT = error("TimeoutExceeded", "Session time budget exhausted (6.0 minutes)")
BUDGET_EXCEEDED = error("BudgetExceeded", "Tool call budget exhausted (40 calls)")
EDIT_MISS = error(
    "FileEditError",
    "Failed to replace: old_string not found. Ensure you're not escaping content incorrectly "
    "and check whitespace, indentation, and context.",
)
