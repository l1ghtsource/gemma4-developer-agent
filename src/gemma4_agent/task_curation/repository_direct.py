from typing import Any, Literal

from pydantic import Field, ValidationError

from gemma4_agent.task_curation.contracts import StrictRecord
from gemma4_agent.task_curation.repository import RepositoryView
from gemma4_agent.task_curation.repository_tools import dispatch, tools


class ReadSource(StrictRecord):
    path: str
    version: Literal["base", "current"] = "current"
    offset: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1)


def direct_initial(
    view: RepositoryView, initial: dict[str, Any], required: list[tuple[str, str]]
) -> dict[str, Any]:
    """Supply exact complete core files; never execute or truncate source."""
    sources = [
        view.read_file(path, version, 0, len(view.text(path, version)))
        for version, path in dict.fromkeys(required)
    ]
    return {**initial, "supplied_sources": sources}


def direct_tools(final_name: str, schema: dict[str, Any]) -> list[dict[str, Any]]:
    available = tools(final_name, schema)
    read = next(row["function"] for row in available if row["function"]["name"] == "read_file")
    read["parameters"] = ReadSource.model_json_schema()
    read["description"] = (
        "Read a source file to resolve a specific outstanding question. By default returns the "
        "complete file. Optional offset and limit are CHARACTERS, not lines. "
        "Supplied sources are already complete and need not be read again."
    )
    return available


def direct_dispatch(view: RepositoryView, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name != "read_file":
        return dispatch(view, name, arguments)
    try:
        args = ReadSource.model_validate(arguments)
        limit = args.limit if args.limit is not None else len(view.text(args.path, args.version))
        result = view.read_file(args.path, args.version, args.offset, limit)
        return {"ok": True, "view": view.label, "view_sha256": view.sha256, **result}
    except ValidationError as exc:
        return {"ok": False, "error": "invalid_tool_arguments", "detail": str(exc)}
    except ValueError as exc:
        return {"ok": False, "error": "repository_access", "detail": str(exc)}
