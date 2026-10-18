import re
import shlex
from dataclasses import dataclass
from typing import Any

from gemma4_agent.trajectories.paths import workspace_path


@dataclass(frozen=True)
class SourceExcerpt:
    path: str
    content: str
    start_line: int | None


def shell_source_excerpt(row: dict[str, Any]) -> SourceExcerpt | None:
    """Recognize literal final shell readers, with an optional observed output marker."""
    if row["tool"] != "run_command":
        return None
    result = row["result"]
    command = row["arguments"].get("command", "")
    if (
        result.get("status") != "ok"
        or result.get("exit_code", 0) != 0
        or not result.get("stdout", "")
        or any(char in command for char in "\n\r`$<>(){}")
    ):
        return None
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        parts: list[list[str]] = [[]]
        separators = []
        for token in lexer:
            if token and set(token) <= set(";&|"):
                separators.append(token)
                parts.append([])
            else:
                parts[-1].append(token)
    except ValueError:
        return None
    if not parts[-1] or (separators and separators[-1] not in {";", "&&"}):
        return None
    for part in parts[:-1]:
        if part[:1] == ["cd"] and part != ["cd", "/workspace"]:
            return None
        if not part or (
            part[0] not in {"cd", "echo", "grep", "rg", "find", "cat", "sed", "head", "tail"}
            and part[:2]
            not in [
                ["git", "grep"],
                ["git", "status"],
                ["git", "log"],
                ["git", "show"],
                ["git", "diff"],
            ]
        ):
            return None
    reader = parts[-1]
    start: int | None
    if len(reader) == 2 and reader[0] == "cat":
        path, start = reader[1], 1
    elif len(reader) == 4 and reader[:2] == ["sed", "-n"]:
        match = re.fullmatch(r"([1-9]\d*)(?:,([1-9]\d*))?p", reader[2])
        if match is None or (match[2] is not None and int(match[2]) < int(match[1])):
            return None
        path, start = reader[3], int(match[1])
    elif (
        len(reader) == 4
        and reader[0] in {"head", "tail"}
        and reader[1] == "-n"
        and re.fullmatch(r"[1-9]\d*", reader[2])
    ):
        path, start = reader[3], 1 if reader[0] == "head" else None
    else:
        return None
    path = workspace_path(path)
    if (
        not path
        or path.startswith(("/", "-"))
        or any(part in {"..", ".git"} for part in path.split("/"))
        or any(char in path for char in "*?[]")
    ):
        return None
    content = result["stdout"]
    preceding = parts[:-1]
    if all(part == ["cd", "/workspace"] for part in preceding):
        return SourceExcerpt(path, content.removesuffix("\n"), start)
    marker = preceding[-1] if preceding else []
    if len(marker) != 2 or marker[0] != "echo" or marker[1].startswith("-"):
        return None
    delimiter = marker[1] + "\n"
    if not marker[1] or content.count(delimiter) != 1:
        return None
    return SourceExcerpt(path, content.split(delimiter, 1)[1].removesuffix("\n"), start)


def merge_observed_lines(existing: dict[int, str], content: str, start_line: int) -> list[str]:
    """Join consistent overlapping/adjacent observations without filling missing lines."""
    current = dict(enumerate(content.splitlines(), start=start_line))
    if any(index in existing and existing[index] != text for index, text in current.items()):
        existing.clear()
    existing.update(current)
    fragments: list[list[str]] = []
    previous = -2
    for index, text in sorted(existing.items()):
        if index != previous + 1:
            fragments.append([])
        fragments[-1].append(text)
        previous = index
    return ["\n".join(fragment) for fragment in fragments]
