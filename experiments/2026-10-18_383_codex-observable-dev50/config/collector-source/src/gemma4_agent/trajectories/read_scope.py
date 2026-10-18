import posixpath
import re
import shlex
from pathlib import PurePosixPath
from typing import Any

from gemma4_agent.trajectories.shell_probes import ProbeSource, command_probe_dependencies


def leading_temporary_script(command: str, *, directory_setup_succeeded: bool = True) -> set[str]:
    """Recognize ownership of a leading literal heredoc, not its behavioral assertions."""
    lines = command.strip().splitlines()
    if not lines:
        return set()
    match = re.fullmatch(
        r"(?:cd\s+(?P<cwd>/(?:tmp|workspace)(?:/[\w.-]+)*)\s*&&\s*)?"
        r"(?:mkdir\s+-p\s+(?P<directory>/tmp/[\w./-]+)\s*&&\s*)?"
        r"cat\s*>\s*(?P<path>[\w./-]+\.py)\s*<<\s*"
        r"(?P<quote>['\"])(?P<delimiter>\w+)(?P=quote)\s*",
        lines[0],
    )
    if not match or match["delimiter"] not in lines[1:]:
        return set()
    if match["directory"] and not directory_setup_succeeded:
        return set()
    if ".." in (
        match["path"] + "/" + (match["cwd"] or "") + "/" + (match["directory"] or "")
    ).split("/"):
        return set()
    path = posixpath.normpath(posixpath.join(match["cwd"] or "/workspace", match["path"]))
    if match["directory"] and posixpath.normpath(match["directory"]) != posixpath.dirname(path):
        return set()
    return {path} if path.startswith("/tmp/") else set()


def literal_investigation_paths(command: str) -> list[str]:
    """Recognize literal shell reader paths, not interpreter execution or quoted search patterns."""
    return [path for path, _ in _literal_investigations(command)]


def _literal_investigations(command: str) -> list[tuple[str, bool]]:
    if any(value in command for value in ("\n", "\r", "`", "<", ">")):
        return []
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        parts: list[tuple[list[str], bool]] = [([], False)]
        for token in lexer:
            if token and set(token) <= set(";&|"):
                parts.append(([], token in {"|", "|&"}))
            else:
                parts[-1][0].append(token)
    except ValueError:
        return []
    paths: list[tuple[str, bool]] = []
    directory = "/workspace"
    for args, piped_input in parts:
        if not args:
            continue
        program = PurePosixPath(args[0]).name
        if program == "cd" and len(args) == 2 and "$" not in args[1]:
            directory = posixpath.normpath(posixpath.join(directory, args[1]))
            continue
        if program not in {"grep", "rg", "find", "cat", "head", "tail", "sed", "ls", "wc"}:
            continue
        operands: list[str] = []
        pattern_files: list[str] = []
        explicit_patterns = False
        recursive_grep = False
        index = 1
        while index < len(args):
            value = args[index]
            if program in {"grep", "rg", "sed"} and (
                value.startswith("--regexp=") or (value.startswith("-e") and len(value) > 2)
            ):
                explicit_patterns = True
                index += 1
                continue
            if program in {"grep", "rg", "sed"} and (
                value.startswith("--file=") or (value.startswith("-f") and len(value) > 2)
            ):
                explicit_patterns = True
                pattern_files.append(
                    value.split("=", 1)[1] if value.startswith("--") else value[2:]
                )
                index += 1
                continue
            if value in {"-e", "--regexp"} and program in {"grep", "rg", "sed"}:
                explicit_patterns = True
                index += 2
                continue
            if value in {"-f", "--file"} and program in {"grep", "rg", "sed"}:
                explicit_patterns = True
                if index + 1 < len(args):
                    pattern_files.append(args[index + 1])
                index += 2
                continue
            if program == "grep":
                if value in {"-d", "--directories"}:
                    recursive_grep |= args[index + 1 : index + 2] == ["recurse"]
                    index += 2
                    continue
                recursive_grep |= (
                    value in {"--recursive", "--dereference-recursive", "--directories=recurse"}
                    or (value.startswith("--rec") and "--recursive".startswith(value))
                    or (
                        value.startswith("-")
                        and not value.startswith("--")
                        and bool(set(value[1:]) & {"r", "R"})
                    )
                )
            valued_options = {
                "-A",
                "-B",
                "-C",
                "-m",
                "-g",
                "--glob",
                "--type",
                "--include",
                "--exclude",
                "--exclude-dir",
                "--max-count",
            }
            if program in {"head", "tail"}:
                valued_options |= {"-n", "-c"}
            if value in valued_options:
                index += 2
                continue
            if program == "find" and value.startswith("-"):
                break
            if not value.startswith("-"):
                operands.append(value)
            index += 1
        if program in {"grep", "rg", "sed"} and not explicit_patterns and "--files" not in args:
            operands = operands[1:]
        if not operands and (
            program in {"ls", "find"}
            or (program == "rg" and (not piped_input or "--files" in args))
            or recursive_grep
        ):
            operands = ["."]
        metadata_only = program == "ls" and all(
            not value.startswith("-")
            or value in {"--all", "--almost-all", "--directory", "--human-readable"}
            or re.fullmatch(r"-[aAlhd1]+", value)
            for value in args[1:]
        )
        paths.extend(
            (posixpath.normpath(posixpath.join(directory, value)), metadata_only)
            for value in pattern_files + operands
            if not any(char in value for char in "$`><")
        )
    return paths


def check_read_scope(ledger: list[dict[str, Any]], allowed_probes: set[str]) -> None:
    """Reject known successful outside-repository lookups before retrying an invalid original."""
    allowed = {posixpath.normpath(posixpath.join("/workspace", path)) for path in allowed_probes}
    probe_folders = {posixpath.dirname(path) for path in allowed if path.startswith("/tmp/checks/")}
    scripts: dict[str, ProbeSource] = {}
    owned_scripts: set[str] = set()
    owned_directories: set[str] = set()
    for index, row in enumerate(ledger):
        result = row["result"]
        if result.get("status") != "ok" or result.get("exit_code", 0) != 0:
            if row["tool"] == "run_command" and result.get("error_type") == "CommandError":
                command_probe_dependencies(row["arguments"].get("command", ""), scripts, index)
                owned_scripts.update(scripts)
                owned_scripts.update(
                    leading_temporary_script(
                        row["arguments"].get("command", ""), directory_setup_succeeded=False
                    )
                )
            continue
        if row["tool"] == "read_file":
            paths = [
                (
                    posixpath.normpath(posixpath.join("/workspace", row["arguments"]["filepath"])),
                    False,
                )
            ]
        elif row["tool"] == "run_command":
            paths = _literal_investigations(row["arguments"].get("command", ""))
        else:
            continue
        for path, metadata_only in paths:
            if (
                path != "/workspace"
                and not path.startswith("/workspace/")
                and path not in allowed
                and path not in owned_scripts
                and not (metadata_only and path in owned_directories)
                and not any(
                    path == folder or path.startswith(folder + "/") for folder in probe_folders
                )
            ):
                raise ValueError(
                    f"Repository source lookup outside the declared workspace scope at action {index}: {path}. "
                    "Use observed repository code and public probes for the diagnosis; a fresh teacher attempt is required."
                )
        if row["tool"] == "run_command":
            command_probe_dependencies(row["arguments"].get("command", ""), scripts, index)
            owned_scripts.update(scripts)
            leading = leading_temporary_script(row["arguments"].get("command", ""))
            owned_scripts.update(leading)
            created_here = leading | {
                path for path, source in scripts.items() if index in source.dependencies
            }
            owned_directories.update(
                posixpath.dirname(path)
                for path in created_here
                if posixpath.dirname(path) != "/tmp"
            )
