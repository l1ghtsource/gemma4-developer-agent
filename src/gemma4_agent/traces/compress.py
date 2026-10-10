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
FAILED_PREFIXES = ("error", "invalid", "unknown tool", "failed")
NEW_FILE = re.compile(r"^--- /dev/null\n\+\+\+ b/(\S+)", re.MULTILINE)
ADDED_TEST = re.compile(r"^\+[ \t]*(?:async[ \t]+)?def[ \t]+(test_\w+)", re.MULTILINE)
REMOVED_TEST = re.compile(r"^-[ \t]*(?:async[ \t]+)?def[ \t]+(test_\w+)", re.MULTILINE)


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


def read_path(call: ToolCall) -> str | None:
    target = call.arguments.get("filepath")
    if call.name == "read_file" and isinstance(target, str):
        return normalize_path(target)
    if call.name == "run_command":
        command = _command(call)
        for segment in re.split(r"[&;|]", command):
            segment = segment.strip()
            try:
                tokens = shlex.split(segment)
            except ValueError:
                tokens = segment.split()
            if not tokens:
                continue
            first = tokens[0]
            if first in ("cat", "head", "tail", "nl") or (first == "sed" and "-n" in tokens):
                candidates = [
                    t
                    for t in tokens[1:]
                    if not t.startswith("-") and not re.fullmatch(r"\d+(?:,\d+)?p?", t)
                ]
                if candidates:
                    return normalize_path(candidates[-1])
    return None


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


def is_failed(call: ToolCall, observation: str) -> bool:
    """Calls that changed nothing because the tool rejected them."""
    text = observation.strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, str):
        text = parsed.strip()
    if isinstance(parsed, dict):
        if str(parsed.get("status", "")).lower() in {"error", "failed"}:
            return True
        if parsed.get("error") and call.name != "run_command":
            return True
        text = str(parsed.get("output") or parsed.get("result") or text)
    lowered = text.lower()
    if call.name == "run_command":
        return lowered.startswith(("unknown tool", "invalid"))
    if call.name == "edit_file" and ("not found" in lowered or "no match" in lowered):
        return True
    return lowered.startswith(FAILED_PREFIXES)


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
            protected = any(read_path(call) in later_edits for call in step.tool_calls)
            found = set().union(*(_tokens(o) for o in step.observations))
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
    return replace(trajectory, steps=tuple(steps), usages=(), compacted=False)


def reads_before_edits(trajectory: Trajectory) -> bool:
    """Every edit_file target was read earlier; write_file may create new files."""
    read: set[str] = set()
    for step in trajectory.steps:
        for call in step.tool_calls:
            if path := read_path(call):
                read.add(path)
            if call.name == "edit_file" and edited_path(call) not in read:
                return False
    return True


def hidden_test_markers(test_patch: str) -> set[str]:
    names = set(ADDED_TEST.findall(test_patch)) - set(REMOVED_TEST.findall(test_patch))
    return names | {PurePosixPath(path).name for path in NEW_FILE.findall(test_patch)}


def mentions_hidden_tests(trajectory: Trajectory, test_patch: str) -> bool:
    markers = hidden_test_markers(test_patch)
    text = " ".join(f"{s.reasoning} {s.content}" for s in trajectory.steps) + trajectory.final_text
    return any(marker in text for marker in markers)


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
