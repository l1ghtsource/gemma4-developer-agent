import json
import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from gemma4_agent.trajectories.tool_guards import protected_write_path

CompletionControl = Literal["ordinary", "budgeted_blind_v1"]


@dataclass(frozen=True)
class CompletionPhase:
    name: Literal["explore", "submit", "final"]
    max_tokens: int


def focused_pytest(command: Any) -> bool:
    """Recognize a restricted direct test invocation, never shell prose or an exit-losing pipe."""
    if not isinstance(command, str) or any(c in command for c in "\n;&|<>`$()"):
        return False
    try:
        args = shlex.split(command)
    except ValueError:
        return False
    if args[:2] == ["uv", "run"]:
        args = args[2:]
    if args and re.fullmatch(r"python(?:3(?:\.\d+)?)?", PurePosixPath(args[0]).name):
        if args[1:3] != ["-m", "pytest"]:
            return False
        args = ["pytest", *args[3:]]
    if not args or PurePosixPath(args[0]).name != "pytest":
        return False
    denied = {
        "--collect-only",
        "--co",
        "--help",
        "-h",
        "--version",
        "--fixtures",
        "--markers",
        "--setup-only",
    }
    if any(a.split("=", 1)[0] in denied for a in args[1:]):
        return False
    values = {
        "-k",
        "-m",
        "-o",
        "-c",
        "-p",
        "--override-ini",
        "--rootdir",
        "--ignore",
        "--confcutdir",
        "--junitxml",
    }
    selectors = []
    skip = False
    for arg in args[1:]:
        if skip:
            skip = False
        elif arg in values:
            skip = True
        elif not arg.startswith("-"):
            selectors.append(arg)
    return not skip and any(
        arg.split("::", 1)[0].endswith(".py") or arg.rstrip("/") in {"test", "tests"}
        for arg in selectors
    )


def public_completion_state(messages: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Derive scheduling evidence from bound public SDK pairs; this cannot certify correctness."""
    edited = checked = submitted = False
    for index, message in enumerate(messages):
        if message["role"] != "tool":
            continue
        previous = messages[index - 1] if index else {}
        calls = previous.get("tool_calls", [])
        if len(calls) != 1 or calls[0].get("id") != message.get("tool_call_id"):
            raise ValueError("Completion control requires bound public SDK observations")
        function = calls[0]["function"]
        if function["name"] != message.get("name"):
            raise ValueError("Completion control SDK name differs from its public action")
        arguments = json.loads(function["arguments"])
        result = json.loads(message["content"])
        if not isinstance(arguments, dict) or not isinstance(result, dict):
            raise ValueError("Completion control requires original SDK object arguments/results")
        if submitted:
            raise ValueError("Completion control refuses tools after successful submission")
        name = function["name"]
        if name in {"edit_file", "write_file"} and result.get("status") == "ok":
            meaningful = (
                isinstance(arguments.get("old_string"), str)
                and isinstance(arguments.get("new_string"), str)
                and bool(arguments["old_string"])
                and arguments["old_string"] != arguments["new_string"]
                if name == "edit_file"
                else isinstance(arguments.get("content"), str) and bool(arguments["content"])
            )
            edited = edited or (meaningful and not protected_write_path(arguments.get("filepath")))
            checked = False
        elif name == "run_command":
            # Unknown commands may change production files; a previous test becomes stale.
            checked = (
                edited
                and focused_pytest(arguments.get("command"))
                and result.get("status") == "ok"
                and type(result.get("exit_code")) is int
                and result["exit_code"] == 0
                and isinstance(result.get("stdout"), str)
                and re.search(r"\b[1-9]\d* passed\b", result["stdout"]) is not None
            )
        elif name == "submit_patch" and result.get("status") == "ok":
            submitted = True
    return edited and checked, submitted


def completion_phase(
    messages: list[dict[str, Any]], remaining: int, response_tokens: int, turns: int
) -> CompletionPhase:
    """Reserve512 submit and1024 final tokens within the original8192 completion budget."""
    if not 0 <= remaining <= 8192 or turns != 60:
        raise ValueError("Budgeted completion requires the original8192 completion/60 turn limits")
    left = turns - sum(m["role"] == "assistant" for m in messages)
    ready, submitted = public_completion_state(messages)
    if left <= 0:
        raise ValueError("No original student turn remains")
    if submitted:
        cap = min(response_tokens, remaining, 1024)
        phase: Literal["explore", "submit", "final"] = "final"
    elif left == 1:
        raise ValueError("No turn remains for a genuine submit and final")
    elif ready and (remaining <= 3072 or left == 2):
        cap = min(response_tokens, 512, remaining - 1024)
        phase = "submit"
    elif left == 2:
        raise ValueError(
            "Closing turn boundary reached without public edit/test scheduling evidence"
        )
    else:
        cap = min(response_tokens, remaining - 1536)
        phase = "explore"
    if cap <= 0:
        raise ValueError("Completion reserve exhausted before genuine submit/final")
    return CompletionPhase(phase, cap)


def require_phase_response(phase: CompletionPhase, message: dict[str, Any]) -> None:
    """Reject a wrong named-tool response without extracting or constructing an alternative call."""
    if phase.name == "submit":
        calls = message.get("tool_calls", [])
        if len(calls) != 1 or calls[0]["function"]["name"] != "submit_patch":
            raise ValueError("Model did not emit the requested original submit_patch call")
        if json.loads(calls[0]["function"]["arguments"]) != {}:
            raise ValueError(
                "Model submit_patch arguments differ from the original no-argument SDK"
            )
