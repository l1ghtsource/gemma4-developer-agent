from typing import Any, Literal

from pydantic import Field, ValidationError

from gemma4_agent.task_curation.contracts import StrictRecord
from gemma4_agent.task_curation.repository import RepositoryView


class ListFiles(StrictRecord):
    prefix: str = ""
    cursor: int = Field(default=0, ge=0)


class SearchText(ListFiles):
    query: str = Field(min_length=1, max_length=1000)
    version: Literal["base", "current"] = "current"


class ReadFile(StrictRecord):
    path: str
    version: Literal["base", "current"] = "current"
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=24000, ge=1, le=24000)


READ_TOOLS = {
    "list_files": (ListFiles, "List source paths. Follow next_cursor for further pages."),
    "search_text": (
        SearchText,
        "Search literal text across repository files. Follow next_cursor; one match per file.",
    ),
    "read_file": (
        ReadFile,
        "Read exact UTF-8 character ranges. Follow next_offset to finish a file. No execution.",
    ),
}


def tools(final_name: str, final_schema: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        (name, description, model.model_json_schema())
        for name, (model, description) in READ_TOOLS.items()
    ]
    rows.append(
        (final_name, "Submit the final result after inspecting required source.", final_schema)
    )
    return [
        {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": schema},
        }
        for name, description, schema in rows
    ]


def dispatch(view: RepositoryView, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Tool mistakes return observations; they are not semantic task failures."""
    try:
        if name not in READ_TOOLS:
            raise ValueError("Unknown repository tool")
        model, _ = READ_TOOLS[name]
        parsed = model.model_validate(arguments)
        result = getattr(view, name)(**parsed.model_dump())
        return {"ok": True, "view": view.label, "view_sha256": view.sha256, **result}
    except ValidationError as exc:
        return {"ok": False, "error": "invalid_tool_arguments", "detail": str(exc)}
    except ValueError as exc:
        return {"ok": False, "error": "repository_access", "detail": str(exc)}
