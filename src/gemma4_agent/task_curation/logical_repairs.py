from pydantic import Field, field_validator

from gemma4_agent.task_curation.contracts import StrictRecord
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.line_repairs import LineEdit, LineRepair, derive_line_repair
from gemma4_agent.task_curation.patches import apply_patch


class LogicalLineEdit(StrictRecord):
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    new_lines: list[str]
    reason: str = Field(min_length=1)

    @field_validator("new_lines")
    @classmethod
    def no_embedded_newlines(cls, lines: list[str]) -> list[str]:
        if any("\n" in line or "\r" in line for line in lines):
            raise ValueError("Logical replacement lines must not contain newline characters")
        return lines


class LogicalLineRepair(StrictRecord):
    possible: bool
    issue_replacement: str | None
    test_edits: list[LogicalLineEdit]
    explanation: str = Field(min_length=1)


def derive_logical_repair(
    issue: str, test_patch: str, bases: dict[str, str], repair: LogicalLineRepair
) -> tuple[str, str, list[dict]]:
    """Serialize declared logical lines; preserve exact raw proposal and applied bytes."""
    files = apply_patch(test_patch, bases) if repair.test_edits else {}
    edits = []
    for edit in repair.test_edits:
        lines = files.get(edit.path, "").splitlines(keepends=True)
        if not 1 <= edit.start_line <= edit.end_line <= len(lines):
            raise ValueError("Logical edit is outside the current test file")
        last = lines[edit.end_line - 1]
        ending = "\r\n" if last.endswith("\r\n") else "\n"
        terminated = last.endswith("\n")
        rendered = ending.join(edit.new_lines)
        if edit.new_lines and (terminated or edit.end_line < len(lines)):
            rendered += ending
        edits.append(
            LineEdit(
                path=edit.path,
                start_line=edit.start_line,
                end_line=edit.end_line,
                new=rendered,
                reason=edit.reason,
            )
        )
    try:
        result_issue, patch, changes = derive_line_repair(
            issue,
            test_patch,
            bases,
            LineRepair(
                possible=repair.possible,
                issue_replacement=repair.issue_replacement,
                test_edits=edits,
                explanation=repair.explanation,
            ),
        )
    except SyntaxError as exc:
        raise TechnicalFailure(
            "repair_python_syntax",
            "Proposed logical-line repair is invalid Python",
            line=exc.lineno,
            column=exc.offset,
            syntax_message=exc.msg,
        ) from exc
    proposals = {(e.path, e.start_line, e.end_line): e for e in repair.test_edits}
    for change in changes:
        proposal = proposals[change["path"], change["start_line"], change["end_line"]]
        change["new_lines"] = proposal.new_lines
        change["serialization"] = "logical_lines_preserve_replaced_boundary_v1"
    return result_issue, patch, changes
