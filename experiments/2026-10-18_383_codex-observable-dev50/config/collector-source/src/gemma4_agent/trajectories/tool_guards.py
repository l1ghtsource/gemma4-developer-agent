import json
from pathlib import PurePosixPath
from typing import Any

from unidiff import PatchSet

from gemma4_agent.trajectories.paths import workspace_path
from gemma4_agent.trajectories.source_views import merge_observed_lines


def edit_anchor_observed(arguments: dict[str, Any], ledger: list[dict[str, Any]]) -> bool:
    """Require an exact edit anchor in actual preceding same-file read observations."""
    path = workspace_path(arguments.get("filepath"))
    old = arguments.get("old_string")
    if path is None or not isinstance(old, str) or not old:
        return False
    visible: list[str] = []
    lines: dict[int, str] = {}
    for row in ledger:
        if (
            workspace_path(row["arguments"].get("filepath")) != path
            or row["result"].get("status") != "ok"
        ):
            continue
        if row["tool"] == "read_file":
            content = row["result"].get("content", "")
            start = row["result"].get("start_line")
            if isinstance(start, int):
                if any(
                    i in lines and lines[i] != text
                    for i, text in enumerate(content.splitlines(), start=start)
                ):
                    visible.clear()
                merged = merge_observed_lines(lines, content, start)
                visible.extend(merged)
            visible.append(content)
        elif row["tool"] == "edit_file":
            previous = row["arguments"].get("old_string")
            new = row["arguments"].get("new_string")
            if isinstance(previous, str) and previous and isinstance(new, str):
                lines.clear()
                visible = [
                    text.replace(previous, new)
                    if previous in text
                    else text[: -len(previous[:-1])] + new.removesuffix("\n")
                    if previous.endswith("\n") and text.endswith(previous[:-1])
                    else text
                    for text in visible
                ]
        elif row["tool"] == "write_file":
            # A new whole-file state requires a fresh read, as in the causal audit.
            visible.clear()
            lines.clear()
    return any(old in text or (old.endswith("\n") and text.endswith(old[:-1])) for text in visible)


def denied_edit(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """Return a counted actual observation before an unread edit can change the workspace."""
    budget_error = ctx.check_budget()
    if budget_error:
        return json.loads(budget_error)
    return {
        "status": "error",
        "error_type": "SourceNotObserved",
        "error_message": (
            "No file changed. Read the complete literal old_string with read_file before editing "
            + str(arguments.get("filepath"))
            + ". Use a short unique anchor or adjacent returned line windows; private patch text, "
            "truncated reads and nonadjacent excerpts do not establish visibility."
        ),
    }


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


def check_guard_ledger(
    ledger: list[dict[str, Any]],
    *,
    guarded_source_edits: bool = False,
    argument_declarations: list[dict[str, Any]] | None = None,
) -> None:
    """Recompute declared write denials from public paths and actual saved outcomes."""
    for index, row in enumerate(ledger):
        if row.get("origin") == "public_argument_guard":
            if argument_declarations is None:
                raise ValueError("Argument guard requires the actual public declarations")
            check_argument_guard_ledger([row], argument_declarations)
            continue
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
        if guarded_source_edits and not protected and row["tool"] == "edit_file":
            observed = edit_anchor_observed(row["arguments"], ledger[:index])
            if not observed and (
                result.get("status") != "error"
                or result.get("error_type")
                not in {"SourceNotObserved", "BudgetExceeded", "TimeoutExceeded"}
                or row.get("origin") != "public_source_edit_guard"
            ):
                raise ValueError("Unread edit did not execute the declared public source guard")
            if observed and result.get("error_type") == "SourceNotObserved":
                raise ValueError("Public source guard rejected an observed edit anchor")


def check_argument_guard_ledger(
    ledger: list[dict[str, Any]], declarations: list[dict[str, Any]]
) -> None:
    """Bind counted argument refusals to the actual public tool schema, not model prose."""
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in declarations}
    for row in ledger:
        if row.get("origin") != "public_argument_guard":
            continue
        schema = schemas[row["tool"]]
        args = row["arguments"]
        invalid = bool(
            set(args) - set(schema.get("properties", {}))
            or set(schema.get("required", [])) - set(args)
            or row.get("positional")
        )
        result = row["result"]
        if (
            not invalid
            or result.get("status") != "error"
            or result.get("error_type")
            not in {"ArgumentsInvalid", "BudgetExceeded", "TimeoutExceeded"}
        ):
            raise ValueError("Argument refusal is not grounded in the actual public declaration")


def check_workspace_writes(patch: str) -> None:
    """Catch shell writes that would otherwise disappear from the SDK's filtered patch."""
    for file in PatchSet(patch):
        if protected_write_path(file.path):
            raise ValueError("PublicWriteViolation: protected workspace changed: " + file.path)


def replay_origin_observed(
    row: dict[str, Any],
    prefix: list[dict[str, Any]],
    *,
    guarded_file_tools: bool,
    guarded_source_edits: bool,
) -> bool:
    """Accept a declared, recomputable guard denial rather than an invented execution."""
    origin = row.get("origin")
    if origin == "executed_in_fresh_native_container":
        return True
    if not guarded_file_tools or row["result"].get("status") != "error":
        return False
    if origin == "public_file_write_guard":
        return (
            row["tool"] in {"edit_file", "write_file"}
            and protected_write_path(row["arguments"].get("filepath"))
            and row["result"].get("error_type") == "FileWriteProtected"
        )
    if origin == "public_source_edit_guard":
        return (
            guarded_source_edits
            and row["tool"] == "edit_file"
            and not protected_write_path(row["arguments"].get("filepath"))
            and not edit_anchor_observed(row["arguments"], prefix)
            and row["result"].get("error_type") == "SourceNotObserved"
        )
    return False
