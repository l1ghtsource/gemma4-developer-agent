import json
import re
from pathlib import PurePosixPath
from typing import Any


def _table_options(text: str) -> set[tuple[int, str]]:
    rows = [line.strip() for line in text.splitlines()]
    options = set()
    for index, line in enumerate(rows):
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in line[1:-1].split("|")]
        if index + 1 < len(rows) and re.fullmatch(r"[| :\-]+", rows[index + 1]):
            continue
        for column, cell in enumerate(cells):
            if re.fullmatch(r"[A-Za-z_][\w.\-]*", cell):
                options.add((column, cell))
    return options


def check_table_retention(issue: str, message: dict[str, Any]) -> None:
    """Conservatively retain named Markdown table options unless the issue names their change."""
    for call in message.get("tool_calls", []):
        function = call["function"]
        if function["name"] != "edit_file":
            continue
        arguments = function["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict) or not all(
            isinstance(arguments.get(key), str) for key in ("filepath", "old_string", "new_string")
        ):
            # Invalid arguments remain the public tool adapter's counted error/recovery path.
            continue
        if PurePosixPath(arguments["filepath"]).suffix.lower() not in {".md", ".markdown"}:
            continue
        old = _table_options(arguments.get("old_string", ""))
        new = _table_options(arguments.get("new_string", ""))
        for column, item in sorted(old - new):
            directive = r"(?:remov\w*|delet\w*|deprecat\w*|replac\w*|renam\w*|correct\w*|chang\w*)"
            named = r"(?<![\w.\-])" + re.escape(item) + r"(?![\w.\-])"
            before = r"(?:the|existing|documented|current|deprecated|old|table|option|attribute|entry|value|named|name|spelling|of)"
            after = r"(?:option|attribute|entry|value|is|must|should|needs|will|be|to|has|been)"
            changes = re.finditer(
                rf"\b{directive}\b\s+(?:{before}\s+){{0,4}}[`'\"]?{named}"
                rf"|{named}[`'\"]?\s+(?:{after}\s+){{0,5}}\b{directive}\b",
                issue,
                re.IGNORECASE,
            )
            authorized = False
            for change in changes:
                clause = re.split(r"[\n.!?;,]", issue[: change.start()])[-1]
                if not re.search(
                    r"\b(?:not|never|without)\b|\b(?:don't|mustn't|shouldn't)\b", clause, re.I
                ):
                    authorized = True
            if authorized:
                continue
            raise ValueError(
                f"Pending Markdown edit removes documented table option {item!r} from column "
                f"{column + 1} without an explicit named change in the original issue. "
                "Insert the new item while retaining existing options. This conservative guard "
                "checks named cells in the edited fragment, not complete documentation semantics."
            )
