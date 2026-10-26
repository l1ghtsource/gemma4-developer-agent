from copy import deepcopy
from pathlib import PurePosixPath
from typing import Any

from pydantic import Field, field_validator

from gemma4_agent.task_curation.contracts import StrictRecord
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.logical_repairs import LogicalLineRepair
from gemma4_agent.task_curation.patches import safe_path

MAX_EDITS = 32
MAX_REPLACEMENT_LINES = 512


class BoundedLineEdit(StrictRecord):
    reason: str = Field(min_length=1)
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    new_lines: list[str] = Field(max_length=MAX_REPLACEMENT_LINES)

    @field_validator("new_lines")
    @classmethod
    def logical_lines(cls, lines: list[str]) -> list[str]:
        if any("\n" in line or "\r" in line for line in lines):
            raise ValueError("Logical replacement lines must not contain newline characters")
        return lines


class BoundedLineRepair(StrictRecord):
    explanation: str = Field(min_length=1)
    possible: bool
    issue_replacement: str | None
    test_edits: list[BoundedLineEdit] = Field(max_length=MAX_EDITS)

    def logical_repair(self) -> LogicalLineRepair:
        return LogicalLineRepair.model_validate(self.model_dump())


def repair_limits(catalog: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Declare a finite small-repair budget, not a bound on all valid solutions."""
    limits = {}
    for source in catalog.values():
        if source.get("kind") != "test" or not isinstance(source.get("path"), str):
            continue
        name = source["path"]
        path = PurePosixPath(safe_path(name))
        count = len(source.get("lines", []))
        if (
            count == 0
            or path.suffix != ".py"
            or path.name in {"conftest.py", "setup.py", "sitecustomize.py"}
        ):
            continue
        if not (
            "tests" in path.parts
            or "test" in path.parts
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
        ):
            continue
        if name in limits:
            raise ValueError("Duplicate current test path in repair catalog")
        limits[name] = {
            "source_lines": count,
            "replacement_lines": min(MAX_REPLACEMENT_LINES, max(32, 2 * count)),
        }
    return limits


def bounded_repair_schema(catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    schema = BoundedLineRepair.model_json_schema()
    # String-length constraints are not used by this decoding profile.
    schema["properties"]["explanation"].pop("minLength", None)
    edit = schema.pop("$defs")["BoundedLineEdit"]
    edit["properties"]["reason"].pop("minLength", None)
    limits = repair_limits(catalog)
    branches = []
    for path, bounds in sorted(limits.items()):
        branch = deepcopy(edit)
        branch["properties"]["path"]["enum"] = [path]
        for key in ["start_line", "end_line"]:
            branch["properties"][key]["maximum"] = bounds["source_lines"]
        branch["properties"]["new_lines"]["maxItems"] = bounds["replacement_lines"]
        branches.append(branch)
    schema["properties"]["test_edits"].update(
        maxItems=min(MAX_EDITS, sum(x["source_lines"] for x in limits.values())),
        items={"anyOf": branches} if branches else {"type": "null"},
    )
    return schema


def audit_bounded_repair(repair: BoundedLineRepair, files: dict[str, str]) -> dict[str, Any]:
    limits = repair_limits(
        {
            p: {"kind": "test", "path": p, "lines": s.splitlines(keepends=True)}
            for p, s in files.items()
        }
    )
    cap = min(MAX_EDITS, sum(x["source_lines"] for x in limits.values()))
    if len(repair.test_edits) > cap:
        raise TechnicalFailure(
            "repair_output_bounds", "Too many edits for current sources", maximum=cap
        )
    for edit in repair.test_edits:
        bound = limits.get(edit.path)
        if (
            bound is None
            or not 1 <= edit.start_line <= edit.end_line <= bound["source_lines"]
            or len(edit.new_lines) > bound["replacement_lines"]
        ):
            raise TechnicalFailure(
                "repair_output_bounds",
                "Edit exceeds the declared source-bound repair budget",
                path=edit.path,
                start_line=edit.start_line,
                end_line=edit.end_line,
                replacement_lines=len(edit.new_lines),
                limits=bound,
            )
    return {"profile": "bounded_repair_v11", "maximum_edits": cap, "per_file": limits}
