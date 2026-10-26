from collections import defaultdict
from pathlib import PurePosixPath

from pydantic import Field

from gemma4_agent.task_curation.contracts import StrictRecord, sha_text
from gemma4_agent.task_curation.patches import apply_patch, safe_path, validated_test_patch


class LineEdit(StrictRecord):
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    new: str
    reason: str = Field(min_length=1)


class LineRepair(StrictRecord):
    possible: bool
    issue_replacement: str | None
    test_edits: list[LineEdit]
    explanation: str = Field(min_length=1)


def derive_line_repair(
    issue: str, test_patch: str, bases: dict[str, str], repair: LineRepair
) -> tuple[str, str, list[dict]]:
    """Apply disjoint ranges against one immutable current version, never shifted coordinates."""
    if not repair.possible:
        raise ValueError("Repair declared impossible")
    updated_issue = issue if repair.issue_replacement is None else repair.issue_replacement
    if not updated_issue.strip():
        raise ValueError("Repair erased the issue")
    if not repair.test_edits:
        return updated_issue, test_patch, []
    files = apply_patch(test_patch, bases)
    grouped: dict[str, list[LineEdit]] = defaultdict(list)
    for edit in repair.test_edits:
        name = safe_path(edit.path)
        path = PurePosixPath(name)
        if (
            name not in files
            or path.suffix != ".py"
            or path.name in {"conftest.py", "setup.py", "sitecustomize.py"}
            or not (
                "tests" in path.parts
                or "test" in path.parts
                or path.name.startswith("test_")
                or path.name.endswith("_test.py")
            )
        ):
            raise ValueError("Repair path is outside original supported test files")
        grouped[name].append(edit)
    changes = []
    for name, edits in grouped.items():
        text = files[name]
        lines = text.splitlines(keepends=True)
        cursor = 0
        output = []
        for edit in sorted(edits, key=lambda e: (e.start_line, e.end_line)):
            start, end = edit.start_line - 1, edit.end_line
            if not cursor <= start < end <= len(lines):
                raise ValueError("Overlapping or out-of-range test edits")
            original = "".join(lines[start:end])
            if original == edit.new:
                raise ValueError("Unchanged test edit")
            output.extend(lines[cursor:start])
            output.append(edit.new)
            cursor = end
            changes.append(
                {**edit.model_dump(), "old": original, "current_file_sha256": sha_text(text)}
            )
        output.extend(lines[cursor:])
        files[name] = "".join(output)
    return updated_issue, validated_test_patch(files, bases), changes
