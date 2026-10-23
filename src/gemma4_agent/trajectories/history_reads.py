import json
import re
import shlex
from pathlib import PurePosixPath
from typing import Any


def literal_history_reads(command: str) -> list[str]:
    """Identify bounded literal Git reads, without claiming general shell mediation."""
    if any(value in command for value in ("\n", "\r", "`", "$(")):
        return []
    try:
        lexer = shlex.shlex(command, posix=False, punctuation_chars=";&|<>")
        lexer.whitespace_split = True
        segments: list[list[str]] = [[]]
        tokens = iter(lexer)
        for token in tokens:
            if token and set(token) <= set(";&|"):
                segments.append([])
            elif token in {"<", ">", ">>", "<&", ">&", "&>", "&>>"}:
                if segments[-1] and segments[-1][-1].isdigit():
                    segments[-1].pop()
                target = next(tokens, None)
                if target is None or set(target) <= set(";&|<>"):
                    return []
                if len(shlex.split(target)) != 1:
                    return []
            elif token and set(token) <= set("<>&"):
                return []
            else:
                values = shlex.split(token)
                if len(values) != 1:
                    return []
                segments[-1].append(values[0])
    except ValueError:
        return []
    reads = []
    for words in segments:
        index = 0
        while index < len(words) and (
            words[index] in {"env", "command", "time", "--", "-i", "--ignore-environment", "-p"}
            or re.fullmatch(r"[A-Za-z_]\w*=.*", words[index])
        ):
            index += 1
        if index >= len(words) or PurePosixPath(words[index]).name != "git":
            continue
        index += 1
        while index < len(words) and words[index].startswith("-"):
            option = words[index]
            index += (
                2
                if option in {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
                else 1
            )
        if index < len(words) and words[index] in {"log", "show", "blame"}:
            reads.append("git " + words[index])
    return reads


def check_history_action(message: dict[str, Any]) -> None:
    """Refuse recognized history-source actions before execution or selection."""
    for call in message.get("tool_calls", []):
        function = call.get("function", {})
        if function.get("name") != "run_command":
            continue
        raw = function.get("arguments")
        arguments = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(arguments, dict) and isinstance(arguments.get("command"), str):
            reads = literal_history_reads(arguments["command"])
            if reads:
                raise ValueError(
                    "Public data policy refuses literal Git history reads: " + ", ".join(reads)
                )
