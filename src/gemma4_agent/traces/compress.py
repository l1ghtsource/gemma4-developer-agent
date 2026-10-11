import json
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

EDIT_TOOLS = frozenset({"edit_file", "write_file"})
INSPECTION_TOOLS = frozenset(
    {"read_file", "get_code_neighbors", "search_similar_code", "get_code_subgraph"}
)
SEARCH_COMMAND = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:grep|rg|git\s+grep|git\s+log|find|ls|cat|head|tail|nl|wc|tree|sed\s+-n)\b"
)
CHECK_COMMAND = re.compile(r"\bpytest\b|\bpython3?\s+(?:-m\s+pytest|-c|\S+\.py)")
WRITE_MARKERS = re.compile(
    r">|(?:\btee\b)|(?:-delete\b)|(?:-exec\b)|(?:\bsed\s+-i\b)|(?:\brm\b)|(?:\bmv\b)|(?:\bcp\b)|(?:\btouch\b)|(?:\bmkdir\b)"
)
PATH_TOKEN = re.compile(r"[\w.-]+(?:/[\w.-]+)*\.(?:py|pyi|cfg|toml|txt|md|rst|json|yaml|yml|ini)\b")
IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
STOPWORDS = frozenset(
    {
        "self",
        "return",
        "import",
        "from",
        "None",
        "True",
        "False",
        "class",
        "pass",
        "raise",
        "with",
        "assert",
        "print",
        "else",
        "elif",
        "while",
        "lambda",
        "yield",
        "async",
        "await",
        "test",
        "tests",
        "value",
        "name",
        "data",
        "args",
        "kwargs",
        "type",
        "this",
        "that",
        "file",
        "line",
        "error",
        "workspace",
    }
)
COMMAND_OUTCOMES = frozenset({"CommandError", "TimeoutExceeded"})
RESULT_TEXT_KEYS = ("stdout", "stderr", "content", "diff", "error_message")
DETAIL_TEXT_KEYS = ("stdout", "stderr")
READ_COMMANDS = frozenset({"cat", "head", "tail", "nl", "less"})
SEGMENT_SEPARATORS = frozenset({"&&", "||", ";", "|"})
REDIRECTION = re.compile(r"&?[<>]+&?")
WRITE_REDIRECTIONS = frozenset({">", ">>", "&>", "&>>"})
LINE_RANGE = re.compile(r"[+-]?\d+(?:,\d+)?p?")
HEREDOC = re.compile(r"(?<!<)<<(?!<)-?[ \t]*(['\"]?)(\w+)\1")
NEW_FILE = re.compile(r"^--- /dev/null\n\+\+\+ b/(\S+)", re.MULTILINE)
ADDED_TEST = re.compile(r"^\+[ \t]*(?:async[ \t]+)?def[ \t]+(test_\w+)", re.MULTILINE)
REMOVED_TEST = re.compile(r"^-[ \t]*(?:async[ \t]+)?def[ \t]+(test_\w+)", re.MULTILINE)
TEST_MODULE = re.compile(r"test_.*\.py|.*_test\.py")


def normalize_path(path: str) -> str:
    path = path.strip()
    for prefix in ("/workspace/", "workspace/", "./"):
        if path.startswith(prefix):
            path = path[len(prefix) :]
    return path


def _command(call: ToolCall) -> str:
    return str(call.arguments.get("command", ""))


def edited_path(call: ToolCall) -> str | None:
    target = call.arguments.get("filepath")
    return normalize_path(target) if call.name in EDIT_TOOLS and isinstance(target, str) else None


def _segments(command: str) -> list[list[str]]:
    """Shell tokens per command segment; heredoc bodies are dropped, lines are separate commands."""
    lines: list[str] = []
    delimiter: str | None = None
    for line in command.replace("\\\n", " ").split("\n"):
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        lines.append(line)
        if match := HEREDOC.search(line):
            delimiter = match.group(2)
    lexer = shlex.shlex(" ; ".join(lines), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return []
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token in SEGMENT_SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(token)
    return [segment for segment in segments if segment]


def _is_heredoc(segment: list[str]) -> bool:
    return any(token.startswith("<<") for token in segment)


def _without_redirections(segment: list[str]) -> list[str]:
    kept: list[str] = []
    target = False
    for token in segment:
        if target:
            target = False
        elif REDIRECTION.fullmatch(token):
            if kept and kept[-1].isdigit():
                kept.pop()
            target = True
        else:
            kept.append(token)
    return kept


def read_paths(call: ToolCall) -> set[str]:
    """Files whose content the call shows: read_file, or file operands of cat-like commands."""
    target = call.arguments.get("filepath")
    if call.name == "read_file" and isinstance(target, str):
        return {normalize_path(target)}
    if call.name != "run_command":
        return set()
    paths: set[str] = set()
    for segment in _segments(_command(call)):
        if _is_heredoc(segment):
            continue
        tokens = _without_redirections(segment)
        if not tokens:
            continue
        operands = [token for token in tokens[1:] if not token.startswith("-")]
        if tokens[0] == "sed" and "-n" in tokens:
            operands = operands[1:]
        elif tokens[0] not in READ_COMMANDS:
            continue
        paths |= {normalize_path(token) for token in operands if not LINE_RANGE.fullmatch(token)}
    return paths


def created_paths(call: ToolCall) -> set[str]:
    """Files the call writes from content the agent wrote itself: write_file and heredocs."""
    target = call.arguments.get("filepath")
    if call.name == "write_file" and isinstance(target, str):
        return {normalize_path(target)}
    if call.name != "run_command":
        return set()
    return {
        normalize_path(segment[index + 1])
        for segment in _segments(_command(call))
        if _is_heredoc(segment)
        for index, token in enumerate(segment[:-1])
        if token in WRITE_REDIRECTIONS
    }


def is_inspection(call: ToolCall) -> bool:
    if call.name in INSPECTION_TOOLS:
        return True
    if call.name != "run_command":
        return False
    command = _command(call)
    if not SEARCH_COMMAND.match(command):
        return False
    cleaned = re.sub(r"\d?>\s*/dev/null", "", command)
    cleaned = re.sub(r"2>&1", "", cleaned)
    return not bool(WRITE_MARKERS.search(cleaned))


def is_check(call: ToolCall) -> bool:
    return call.name == "run_command" and bool(CHECK_COMMAND.search(_command(call)))


def _parsed_result(observation: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(observation)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def tool_error(observation: str) -> str | None:
    """The error type of a tool result: swegemma error results and ADK argument errors."""
    parsed = _parsed_result(observation)
    if parsed is None:
        return None
    if parsed.get("status") == "error":
        return str(parsed.get("error_type") or "UnknownError")
    error = parsed.get("error")
    if "status" not in parsed and isinstance(error, str) and error.startswith("Invoking"):
        return "ArgumentError"
    return None


def is_failed(call: ToolCall, observation: str) -> bool:
    """Calls that changed nothing because the tool rejected them; a nonzero exit is still work."""
    error = tool_error(observation)
    if call.name == "run_command":
        return error is not None and error not in COMMAND_OUTCOMES
    return error is not None


def _result_text(observation: str) -> str:
    """Decoded text fields of a JSON tool result; other observations as they are."""
    parsed = _parsed_result(observation)
    if parsed is None:
        return observation
    values = [parsed.get(key) for key in RESULT_TEXT_KEYS]
    details = parsed.get("details")
    if isinstance(details, dict):
        values += [details.get(key) for key in DETAIL_TEXT_KEYS]
    return "\n".join(value for value in values if isinstance(value, str))


def _tokens(text: str) -> set[str]:
    tokens = {word for word in IDENTIFIER.findall(text) if word not in STOPWORDS}
    for path in PATH_TOKEN.findall(text):
        tokens |= {path, normalize_path(path), PurePosixPath(path).name}
    return tokens


def _signature(call: ToolCall) -> str:
    return call.name + json.dumps(call.arguments, sort_keys=True)


def _until_submit(steps: list[Step]) -> list[Step]:
    last_submit = max(
        (i for i, s in enumerate(steps) if any(c.name == "submit_patch" for c in s.tool_calls)),
        default=-1,
    )
    if last_submit >= 0:
        return steps[: last_submit + 1]
    return steps


def _without_repeats(steps: list[Step]) -> list[Step]:
    kept: list[Step] = []
    seen: set[tuple[str, str]] = set()
    for step in steps:
        if not all(is_inspection(call) for call in step.tool_calls):
            seen.clear()
            kept.append(step)
            continue
        keys = {(_signature(c), o) for c, o in zip(step.tool_calls, step.observations, strict=True)}
        if keys <= seen:
            continue
        seen |= keys
        kept.append(step)
    return kept


def _last_check_only(steps: list[Step]) -> list[Step]:
    last_edit = max(
        (i for i, s in enumerate(steps) if any(c.name in EDIT_TOOLS for c in s.tool_calls)),
        default=-1,
    )
    checks = [
        i for i, s in enumerate(steps) if i > last_edit and all(is_check(c) for c in s.tool_calls)
    ]
    dropped = set(checks[:-1])
    return [step for index, step in enumerate(steps) if index not in dropped]


def _without_dead_ends(steps: list[Step]) -> list[Step]:
    kept: list[Step] = []
    later_tokens: set[str] = set()
    later_edits: set[str] = set()
    for step in reversed(steps):
        if all(is_inspection(call) for call in step.tool_calls):
            protected = any(read_paths(call) & later_edits for call in step.tool_calls)
            found = set().union(*(_tokens(_result_text(o)) for o in step.observations))
            if not protected and not found & later_tokens:
                continue
        kept.append(step)
        for call in step.tool_calls:
            later_tokens |= _tokens(" ".join(str(value) for value in call.arguments.values()))
            if path := edited_path(call):
                later_edits.add(path)
    return list(reversed(kept))


def prune(trajectory: Trajectory) -> Trajectory:
    """Ladder level L1: deterministic removal of actions that do not lead to the patch."""
    steps = _until_submit(list(trajectory.steps))
    steps = [s for s in steps if s.tool_calls]
    steps = [s for s in steps if not all(c.name == "get_status" for c in s.tool_calls)]
    steps = [
        s
        for s in steps
        if not all(is_failed(c, o) for c, o in zip(s.tool_calls, s.observations, strict=True))
    ]
    steps = _without_dead_ends(_last_check_only(_without_repeats(steps)))
    return replace(
        trajectory,
        steps=tuple(steps),
        usages=(),
        compacted=False,
        summaries=(),
        final_reasoning="",
        summary_reasonings=(),
    )


def reads_before_edits(trajectory: Trajectory) -> bool:
    """Every edit_file target was read, or created by the agent, earlier."""
    known: set[str] = set()
    for step in trajectory.steps:
        for call in step.tool_calls:
            known |= read_paths(call) | created_paths(call)
            if call.name == "edit_file" and edited_path(call) not in known:
                return False
    return True


def hidden_test_markers(test_patch: str) -> set[str]:
    """Added test names, and added files: a test module by name, any other file by path."""
    markers = set(ADDED_TEST.findall(test_patch)) - set(REMOVED_TEST.findall(test_patch))
    for path in NEW_FILE.findall(test_patch):
        name = PurePosixPath(path).name
        markers.add(name if TEST_MODULE.fullmatch(name) else path)
    return markers


def names_hidden_tests(text: str, test_patch: str) -> bool:
    """The text names a test or a test file that `test_patch` adds, as a whole word."""
    return any(
        re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", text)
        for marker in hidden_test_markers(test_patch)
    )


def mentions_hidden_tests(trajectory: Trajectory, test_patch: str) -> bool:
    text = " ".join(
        [
            *(f"{step.reasoning} {step.content}" for step in trajectory.steps),
            trajectory.final_reasoning,
            trajectory.final_text,
            *trajectory.summary_reasonings,
            *trajectory.summaries,
        ]
    )
    return names_hidden_tests(text, test_patch)


MAX_RESULT_CHARS = 1500
REWRITE_INSTRUCTION = (
    "You shorten the private reasoning of a coding agent. Using only the issue, the actions "
    "and results so far and the original reasoning, write at most three sentences (under 80 "
    "tokens) that justify the next action. Do not mention anything the agent has not seen yet. "
    "Output only the sentences."
)


@dataclass(frozen=True)
class RewriteRequest:
    problem_statement: str
    history: str
    reasoning: str
    next_action: str


def rewrite_requests(trajectory: Trajectory, problem_statement: str) -> list[RewriteRequest]:
    requests: list[RewriteRequest] = []
    history: list[str] = []
    for step in trajectory.steps:
        action = json.dumps([{"name": c.name, "arguments": c.arguments} for c in step.tool_calls])
        requests.append(
            RewriteRequest(problem_statement, "\n".join(history), step.reasoning, action)
        )
        for call, result in zip(step.tool_calls, step.observations, strict=True):
            arguments = json.dumps(call.arguments)[:500]
            history.append(f"ACTION {call.name} {arguments}\nRESULT {result[:MAX_RESULT_CHARS]}")
    return requests


def shorten_reasoning(
    trajectory: Trajectory, problem_statement: str, rewrite: Callable[[RewriteRequest], str]
) -> Trajectory:
    """Ladder level L2: replace each thought with a short rationale for the same action."""
    steps = tuple(
        replace(step, reasoning=rewrite(request).strip()) if step.reasoning else step
        for step, request in zip(
            trajectory.steps, rewrite_requests(trajectory, problem_statement), strict=True
        )
    )
    return replace(trajectory, steps=steps)


def rewrite_messages(request: RewriteRequest) -> list[dict[str, str]]:
    history = request.history[-12000:] or "(nothing yet)"
    return [
        {"role": "system", "content": REWRITE_INSTRUCTION},
        {
            "role": "user",
            "content": (
                f"Issue:\n{request.problem_statement}\n\nSo far:\n{history}\n\n"
                f"Original reasoning:\n{request.reasoning}\n\nNext action:\n{request.next_action}"
            ),
        },
    ]


def rewrite_text(choice: dict[str, Any]) -> str:
    """Extract and validate rewritten text, enforcing the 80-token bound."""
    content = (choice["message"].get("content") or "").strip()
    if not content:
        raise ValueError("Empty rewrite")
    if choice.get("finish_reason") == "length":
        last_period = max(
            content.rfind("."),
            content.rfind("!"),
            content.rfind("?"),
        )
        if last_period == -1:
            raise ValueError("Truncated rewrite without a complete sentence")
        content = content[: last_period + 1].strip()
    return content


def gemma_rewriter(port: int, *, max_tokens: int = 80) -> Callable[[RewriteRequest], str]:
    def rewrite(request: RewriteRequest) -> str:
        response = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": MODEL_ALIAS,
                "messages": rewrite_messages(request),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
            trust_env=False,
        )
        response.raise_for_status()
        return rewrite_text(response.json()["choices"][0])

    return rewrite
