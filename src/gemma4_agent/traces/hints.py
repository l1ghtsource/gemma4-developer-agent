import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.traces.compress import _result_text, _tokens, names_hidden_tests
from gemma4_agent.traces.cost import TraceCost
from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.tasks import TaskRecord
from gemma4_agent.traces.trajectory import Trajectory, message_text

HINT_LEVELS = ("h1", "h2", "h3")
HINTED_SAMPLES = tuple(f"{level}{copy}" for level in HINT_LEVELS for copy in "ab")
HINTS_FILE = "hints.jsonl"
MAX_HINT_CHARS = 600
MIN_GOLD_LINE_CHARS = 20
MAX_ATTEMPTS = 3
FAILED_PATCH_CHARS = 3000
CONTEXT_CHARS = 12000
HINT_TEMPERATURE = 0.2
HINT_MAX_TOKENS = 8192
UNBOUNDED_SAMPLE = re.compile(r"u\d+")
HINTED_SAMPLE = re.compile(r"h[123][ab]")
CODE_FENCE = re.compile(r"```|~~~")
DIFF_MARKER = re.compile(
    r"diff --git |@@ -\d+(?:,\d+)? \+\d+"
    r"|^(?:index [0-9a-f]{7,}\.\.[0-9a-f]{7,}|--- (?:a/|/dev/null)|\+\+\+ (?:b/|/dev/null))",
    re.MULTILINE,
)
HINT_REFERENCE = re.compile(
    r"(?<!type )\bthe hints?\b|(?<!type )\bhints section\b|##\s*hints\b|\bas hinted\b"
    r"|\bprovided hints?\b",
    re.IGNORECASE,
)
CLOSED_THINKING = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.DOTALL)
OPEN_THINKING = re.compile(r"<\|channel>.*|<think>.*", re.DOTALL)

HINT_RULES = (
    "You write hints for a coding agent that failed to fix a GitHub issue. You know the real fix "
    "and the agent does not. Write one short hint that helps the agent find the fix on its own.\n\n"
    "Rules:\n"
    "- English prose under 600 characters; aim for 400 or fewer.\n"
    "- No code blocks, no diff or patch syntax, no copied lines of the real fix.\n"
    "- Do not name any test function or test file.\n"
    "- Do not write the fix; say in words what to look at or what to change.\n"
    "- Output only the hint."
)
LEVEL_INSTRUCTIONS = {
    "h1": (
        "Level: direction. Write 1-2 sentences saying what the failed attempt missed or what is "
        "conceptually wrong with it. Do not use any identifier (function, class, variable, file or "
        "module name) from the real fix unless the issue text already contains it."
    ),
    "h2": (
        "Level: location. Write the direction in 1-2 sentences, then name the file, module, "
        "class or function that has to change."
    ),
    "h3": (
        "Level: behavior. Write the direction and the location, then describe in words the "
        "behavior the tests check once the fix is in."
    ),
}
REJECTION_TEXT = {
    "empty": "it was empty",
    "truncated": "it was cut off before it ended",
    "too_long": "it is longer than 600 characters",
    "code_fence": "it contains a code fence",
    "diff_marker": "it contains diff or patch syntax",
    "gold_line": "it repeats a line of the real fix",
    "hidden_test_name": "it names a test",
}


def is_unbounded(sample: str) -> bool:
    return UNBOUNDED_SAMPLE.fullmatch(sample) is not None


def is_hinted(sample: str) -> bool:
    return HINTED_SAMPLE.fullmatch(sample) is not None


def hint_level(sample: str) -> str:
    """`h2` for the samples `h2a` and `h2b`."""
    return sample[:2]


def hinted_samples(hints: dict[str, str | None]) -> list[str]:
    """The samples of the levels that have a hint; a level with a null hint is skipped."""
    return [sample for sample in HINTED_SAMPLES if hints.get(hint_level(sample))]


def _flat(text: str) -> str:
    return " ".join(text.split())


def gold_lines(patch: str) -> set[str]:
    """Whitespace-normalized hunk lines of the patch with at least 20 characters."""
    lines: set[str] = set()
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("@@"):
            in_hunk = True
        elif line.startswith("diff --git"):
            in_hunk = False
        elif in_hunk and not line.startswith("\\"):
            body = _flat(line[1:])
            if len(body) >= MIN_GOLD_LINE_CHARS:
                lines.add(body)
    return lines


def patch_tokens(patch: str) -> set[str]:
    """Identifier tokens of the changed lines, the hunk headers and the touched file paths."""
    tokens: set[str] = set()
    for line in patch.splitlines():
        if line.startswith(("--- ", "+++ ")):
            path = line[4:].strip().removeprefix("a/").removeprefix("b/")
            if path != "/dev/null":
                tokens |= _tokens(path)
        elif line.startswith("@@"):
            tokens |= _tokens(line.rsplit("@@", 1)[-1])
        elif line.startswith(("+", "-")):
            tokens |= _tokens(line[1:])
    return tokens


def validate_hint(text: str, level: str, task: TaskRecord) -> list[str]:
    """Why the hint is rejected, in a fixed order; empty when it is valid."""
    hint = text.strip()
    if not hint:
        return ["empty"]
    reasons: list[str] = []
    if len(hint) > MAX_HINT_CHARS:
        reasons.append("too_long")
    if CODE_FENCE.search(hint):
        reasons.append("code_fence")
    if DIFF_MARKER.search(hint):
        reasons.append("diff_marker")
    flat = _flat(hint)
    if any(line in flat for line in gold_lines(task.patch)):
        reasons.append("gold_line")
    if names_hidden_tests(hint, task.test_patch):
        reasons.append("hidden_test_name")
    if level == "h1":
        gold_only = patch_tokens(task.patch) - _tokens(task.problem_statement)
        if found := sorted(_tokens(hint) & gold_only):
            reasons.append("gold_identifier:" + ",".join(found[:5]))
    return reasons


def reply_hint(choice: dict[str, Any]) -> str:
    """The hint in a completion choice: its content, never the separately returned reasoning."""
    content = message_text(choice["message"].get("content"))
    return OPEN_THINKING.sub("", CLOSED_THINKING.sub("", content)).strip()


@dataclass(frozen=True)
class FailedAttempt:
    sample: str
    patch: str
    verification: dict[str, Any]


def failed_attempt(runs: dict[str, dict[str, Any]]) -> FailedAttempt | None:
    """The cheapest unbounded run, preferring runs that produced a patch."""
    candidates = [
        (
            not (status["phase1"].get("patch") or "").strip(),
            TraceCost(**status["cost"]).l4_seconds,
            sample,
        )
        for sample, status in runs.items()
        if is_unbounded(sample) and status.get("status") == "rollout_done"
    ]
    if not candidates:
        return None
    sample = min(candidates)[2]
    status = runs[sample]
    return FailedAttempt(sample, status["phase1"].get("patch") or "", status["verification"])


def _cut(text: str, limit: int = CONTEXT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + "\n[truncated]"


def _attempt_text(attempt: FailedAttempt | None) -> str:
    if attempt is None:
        return "## Failed attempt\nNo failed attempt is available."
    verification = attempt.verification
    outcome = "resolved" if verification.get("resolved") else "not resolved"
    failing = ", ".join(verification.get("failed_tests") or [])[:CONTEXT_CHARS]
    return (
        f"## Failed attempt\nPatch (first {FAILED_PATCH_CHARS} characters):\n"
        f"{attempt.patch[:FAILED_PATCH_CHARS] or '(empty patch)'}\n\n"
        f"## Verification result\nThe attempt is {outcome}; exit code "
        f"{verification.get('exit_code')}.\nTests still failing: {failing or 'none'}\n"
        f"End of the test log:\n{(verification.get('log_tail') or '')[-1500:]}"
    )


def _rejection_message(reasons: Sequence[str]) -> str:
    text = []
    for reason in reasons:
        name, _, detail = reason.partition(":")
        if name == "gold_identifier":
            text.append(f"it uses {detail}, which the real fix has and the issue does not")
        else:
            text.append(REJECTION_TEXT.get(name, name))
    return (
        "That hint was rejected: " + "; ".join(text) + ". Write a new hint that follows every rule."
    )


def hint_messages(
    level: str,
    task: TaskRecord,
    attempt: FailedAttempt | None,
    rejected: Sequence[tuple[str, Sequence[str]]] = (),
) -> list[dict[str, str]]:
    """The writer's conversation: the task material, then each rejected hint with its reasons."""
    tests = "\n".join(f"- {test}" for test in task.fail_to_pass)
    material = (
        f"## Issue\n{_cut(task.problem_statement)}\n\n"
        f"## Real fix (gold patch)\n{_cut(task.patch)}\n\n"
        f"## Tests that must pass after the fix\n{tests}\n\n{_attempt_text(attempt)}"
    )
    messages = [
        {"role": "system", "content": f"{HINT_RULES}\n\n{LEVEL_INSTRUCTIONS[level]}"},
        {"role": "user", "content": material},
    ]
    for text, reasons in rejected:
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": _rejection_message(reasons)})
    return messages


HintWriter = Callable[[list[dict[str, str]]], dict[str, Any]]


def gemma_hint_writer(
    port: int, *, transport: httpx.BaseTransport | None = None, max_tokens: int = HINT_MAX_TOKENS
) -> HintWriter:
    """Chat completions on a Gemma replica with thinking on; returns the first choice."""

    def write(messages: list[dict[str, str]]) -> dict[str, Any]:
        with httpx.Client(transport=transport, timeout=1900, trust_env=False) as client:
            response = client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": MODEL_ALIAS,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": HINT_TEMPERATURE,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )
        response.raise_for_status()
        return response.json()["choices"][0]

    return write


@dataclass(frozen=True)
class HintRecord:
    instance_id: str
    level: str
    hint: str | None
    attempts: int
    rejections: tuple[tuple[str, ...], ...]

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "HintRecord":
        rejections = tuple(tuple(reasons) for reasons in data["rejections"])
        return cls(data["instance_id"], data["level"], data["hint"], data["attempts"], rejections)


def write_hint(
    level: str, task: TaskRecord, attempt: FailedAttempt | None, write: HintWriter
) -> HintRecord:
    """Up to three attempts at one level; a level without a valid hint gets none."""
    rejected: list[tuple[str, Sequence[str]]] = []
    for _ in range(MAX_ATTEMPTS):
        choice = write(hint_messages(level, task, attempt, rejected))
        text = reply_hint(choice)
        reasons = (
            ["truncated"]
            if choice.get("finish_reason") == "length"
            else validate_hint(text, level, task)
        )
        if not reasons:
            return HintRecord(
                task.instance_id,
                level,
                text,
                len(rejected) + 1,
                tuple(tuple(r) for _, r in rejected),
            )
        rejected.append((text, reasons))
    return HintRecord(
        task.instance_id, level, None, MAX_ATTEMPTS, tuple(tuple(r) for _, r in rejected)
    )


def write_hints(
    task: TaskRecord, attempt: FailedAttempt | None, write: HintWriter
) -> list[HintRecord]:
    return [write_hint(level, task, attempt, write) for level in HINT_LEVELS]


def write_hints_file(path: Path, records: Sequence[HintRecord]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(json.dumps(asdict(record)) + "\n" for record in records))
    os.replace(temporary, path)


def read_hints(campaign: Path) -> dict[str, dict[str, str | None]]:
    """The campaign's hints by task and level; empty before the hints stage ran."""
    path = campaign / HINTS_FILE
    hints: dict[str, dict[str, str | None]] = {}
    for line in path.read_text().splitlines() if path.is_file() else []:
        if line.strip():
            record = json.loads(line)
            hints.setdefault(record["instance_id"], {})[record["level"]] = record["hint"]
    return hints


def hint_only_tokens(hint: str, problem_statement: str) -> set[str]:
    """Identifier tokens of the hint that the problem statement does not contain."""
    return _tokens(hint) - _tokens(problem_statement)


def refers_to_hint(text: str) -> bool:
    """The text mentions the hint itself; Python type hints are not a mention."""
    return HINT_REFERENCE.search(text) is not None


def _argument_text(call: Any) -> str:
    return " ".join(str(value) for value in call.arguments.values())


def _first_token(texts: Sequence[str], hint_only: set[str], seen: set[str]) -> str | None:
    found = hint_only - seen
    for text in texts:
        if hits := found & _tokens(text):
            return min(hits)
    return None


def leakage_reasons(trajectory: Trajectory, hint: str, problem_statement: str) -> list[str]:
    """Why a hint-free replay of a hinted run still carries the hint, or an empty list.

    A thought, reply, summary or tool-call argument must not hold a hint-only token before the
    token first appears in a tool observation (a step's text precedes its own observations), and
    no thought, reply or summary may refer to the hint. Summaries and the closing text come last.
    """
    if not hint.strip():
        return []
    hint_only = hint_only_tokens(hint, problem_statement)
    seen: set[str] = set()
    token: str | None = None
    where = ""
    reference = ""
    for index, step in enumerate(trajectory.steps):
        spoken = [step.reasoning, step.content]
        if token is None and (
            hit := _first_token([*spoken, *map(_argument_text, step.tool_calls)], hint_only, seen)
        ):
            token, where = hit, f"step{index}"
        if not reference and any(refers_to_hint(text) for text in spoken):
            reference = f"step{index}"
        for observation in step.observations:
            seen |= _tokens(_result_text(observation))
    closing = [trajectory.final_reasoning, trajectory.final_text]
    summaries = [*trajectory.summary_reasonings, *trajectory.summaries]
    for label, texts in (("final", closing), ("summary", summaries)):
        if token is None and (hit := _first_token(texts, hint_only, seen)):
            token, where = hit, label
        if not reference and any(refers_to_hint(text) for text in texts):
            reference = label
    reasons = [f"hint_leak_token:{where}:{token}"] if token is not None else []
    return reasons + ([f"hint_leak_reference:{reference}"] if reference else [])
