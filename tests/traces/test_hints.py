import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pytest

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.hints import (
    HINT_LEVELS,
    HINTED_SAMPLES,
    FailedAttempt,
    HintRecord,
    code_tokens,
    failed_attempt,
    gemma_hint_writer,
    hint_level,
    hint_messages,
    hinted_samples,
    is_hinted,
    is_unbounded,
    read_hints,
    reply_hint,
    validate_hint,
    write_hint,
    write_hints,
    write_hints_file,
)
from gemma4_agent.traces.tasks import TaskRecord
from tests.traces.conftest import build_task

GOLD = (
    "diff --git a/wtforms/fields/core.py b/wtforms/fields/core.py\n"
    "--- a/wtforms/fields/core.py\n"
    "+++ b/wtforms/fields/core.py\n"
    "@@ -10,3 +10,5 @@ class Flags:\n"
    "     def __getattr__(self, name):\n"
    "-        return False\n"
    "+        if name.startswith('_'):\n"
    "+            raise AttributeError(name)\n"
    "+        return None\n"
)
TESTS = (
    "diff --git a/tests/test_fields.py b/tests/test_fields.py\n"
    "--- a/tests/test_fields.py\n"
    "+++ b/tests/test_fields.py\n"
    "@@ -1,1 +1,3 @@\n"
    "+def test_flags_none():\n"
    "+    assert flags.sentinel_marker is None\n"
)
ISSUE = "Flags should return None for missing attributes."


@pytest.fixture
def task() -> TaskRecord:
    return build_task(patch=GOLD, test_patch=TESTS, problem_statement=ISSUE)


CLEAN = "The attempt changes the wrong place and never handles the case of missing keys."


def test_a_short_plain_hint_is_valid_at_every_level(task: TaskRecord) -> None:
    assert [validate_hint(CLEAN, level, task) for level in HINT_LEVELS] == [[], [], []]


@pytest.mark.parametrize(("size", "reasons"), [(600, []), (601, ["too_long"])])
def test_a_hint_may_have_at_most_600_characters(
    task: TaskRecord, size: int, reasons: list[str]
) -> None:
    assert validate_hint("a" * size, "h2", task) == reasons


@pytest.mark.parametrize("text", ["", "   \n"])
def test_an_empty_hint_is_rejected(task: TaskRecord, text: str) -> None:
    assert validate_hint(text, "h2", task) == ["empty"]


@pytest.mark.parametrize(
    "text",
    [
        "Use this:\n```python\nx = 1\n```",
        "Use ~~~ fences ~~~ to quote.",
    ],
)
def test_a_code_fence_is_rejected(task: TaskRecord, text: str) -> None:
    assert validate_hint(text, "h2", task) == ["code_fence"]


@pytest.mark.parametrize(
    "text",
    [
        "See diff --git a/x.py b/x.py for the change.",
        "The hunk @@ -1,2 +1,3 @@ shows it.",
        "Change\n--- a/x.py\n+++ b/x.py\nthis file.",
        "index 83db48f..bf2a3c1 100644\nchange it",
    ],
)
def test_a_diff_marker_is_rejected(task: TaskRecord, text: str) -> None:
    assert validate_hint(text, "h2", task) == ["diff_marker"]


def test_a_hint_that_repeats_a_gold_patch_line_is_rejected(task: TaskRecord) -> None:
    # The gold line is "raise AttributeError(name)" once whitespace is normalized.
    text = "Look at what happens when you   raise\n AttributeError(name) for private keys."
    assert validate_hint(text, "h2", task) == ["gold_line"]


def test_gold_patch_lines_shorter_than_20_characters_may_be_repeated(task: TaskRecord) -> None:
    assert len("return None") < 20
    assert validate_hint("Make it return None instead of False.", "h2", task) == []


def test_unchanged_context_lines_of_the_gold_patch_count_too(task: TaskRecord) -> None:
    assert validate_hint("It is the def __getattr__(self, name): method.", "h2", task) == [
        "gold_line"
    ]


def test_a_hint_that_names_a_test_the_test_patch_adds_is_rejected(task: TaskRecord) -> None:
    assert validate_hint("Make test_flags_none pass.", "h3", task) == ["hidden_test_name"]
    assert validate_hint("Make test_flags_other pass.", "h3", task) == []


def test_the_direction_level_forbids_gold_patch_names_the_issue_lacks(task: TaskRecord) -> None:
    text = "The attempt should call `startswith` on the key."
    assert validate_hint(text, "h1", task) == ["gold_identifier:startswith"]
    assert validate_hint(text, "h2", task) == []
    assert validate_hint(text, "h3", task) == []


def test_plain_english_words_of_the_gold_patch_are_not_forbidden_at_the_direction_level(
    task: TaskRecord,
) -> None:
    # "startswith", "raise" and "name" occur in the gold patch, but not as code-like tokens.
    text = "The attempt should check whether the key startswith an underscore and raise an error."
    assert validate_hint(text, "h1", task) == []


def test_a_call_in_the_hint_is_a_code_like_token(task: TaskRecord) -> None:
    assert validate_hint("Never call startswith() here.", "h1", task) == [
        "gold_identifier:startswith"
    ]


def test_the_direction_level_allows_names_the_issue_contains(task: TaskRecord) -> None:
    assert validate_hint("The Flags lookup misses the None case.", "h1", task) == []
    assert validate_hint("The `Flags` lookup misses the `None` case.", "h1", task) == []


def test_the_direction_level_forbids_the_files_of_the_gold_patch(task: TaskRecord) -> None:
    reasons = validate_hint("Change core.py instead.", "h1", task)
    assert reasons == ["gold_identifier:core.py"]
    assert validate_hint("Change core.py instead.", "h2", task) == []


def test_the_direction_level_forbids_a_gold_name_inside_a_dotted_name(task: TaskRecord) -> None:
    reasons = validate_hint("Look at `Flags.__getattr__` again.", "h1", task)
    assert reasons == ["gold_identifier:__getattr__"]


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        ("Fix flush_buffer in the loop", {"flush_buffer"}),
        ("Rename getAttr and FlagSet", {"getAttr", "FlagSet"}),
        ("Edit setup.cfg and README.md", {"setup.cfg", "README.md"}),
        ("Open pkg/flags/core.py", {"pkg/flags/core.py", "core.py"}),
        ("Look at Flags.__getattr__", {"Flags.__getattr__", "__getattr__"}),
        ("Look at `Flags.__getattr__`", {"Flags.__getattr__", "Flags", "__getattr__"}),
        ("The attempt never calls reset() on close", {"reset"}),
        ("The attempt skips `frames` entirely", {"frames"}),
        ("Use `dict.get` here", {"dict.get"}),
    ],
)
def test_code_like_tokens_are_names_with_a_code_shape(hint: str, expected: set[str]) -> None:
    assert code_tokens(hint) == expected


@pytest.mark.parametrize(
    "hint",
    [
        "The attempt only patches the symptom, so pending frames are lost.",
        "Flags should handle the missing keys and return the default value.",
        "Do it, e.g. with the parser, i.e. at load time.",
        "Return `None`, `True` or a `dict` and never `raise` here.",
        "Keep `ab` and `x_` short.",
    ],
)
def test_plain_words_keywords_builtins_and_short_names_are_not_code_like(hint: str) -> None:
    assert code_tokens(hint) == set()


def test_a_hint_with_several_problems_reports_each_in_a_fixed_order(task: TaskRecord) -> None:
    text = "```\n" + "x" * 600 + "\n```\ntest_flags_none"
    assert validate_hint(text, "h2", task) == ["too_long", "code_fence", "hidden_test_name"]


def test_the_reply_is_the_content_without_the_reasoning() -> None:
    choice = {
        "message": {"content": "  Fix the lookup.\n", "reasoning_content": "Secret thinking."},
        "finish_reason": "stop",
    }
    assert reply_hint(choice) == "Fix the lookup."


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("<|channel>thought\nHmm.<channel|>Fix the lookup.", "Fix the lookup."),
        ("<think>Hmm.</think>\n\nFix the lookup.", "Fix the lookup."),
        ("<|channel>thought\nnever finished", ""),
        (None, ""),
    ],
)
def test_thinking_that_leaks_into_the_content_is_stripped(
    content: str | None, expected: str
) -> None:
    assert reply_hint({"message": {"content": content}}) == expected


def failed(patch: str = "diff --git a/x b/x\n+changed\n") -> FailedAttempt:
    verification = {
        "resolved": False,
        "exit_code": 1,
        "failed_tests": ["tests/test_fields.py::test_flags_none"],
        "log_tail": "AssertionError: False is not None",
    }
    return FailedAttempt("u2", patch, verification)


def prompt(messages: list[dict[str, str]]) -> str:
    return "\n".join(message["content"] for message in messages)


def test_the_hint_writer_sees_the_issue_the_gold_patch_the_tests_and_the_failed_attempt(
    task: TaskRecord,
) -> None:
    text = prompt(hint_messages("h2", task, failed()))
    assert ISSUE in text
    assert GOLD in text
    assert "tests/test_fields.py::test_flags_none" in text
    assert "+changed" in text
    assert "AssertionError: False is not None" in text
    assert "sentinel_marker" not in text


def test_only_the_first_3000_characters_of_the_failed_patch_are_shown(task: TaskRecord) -> None:
    text = prompt(hint_messages("h2", task, failed("a" * 3000 + "b" * 50)))
    assert "a" * 3000 in text
    assert "a" * 3000 + "b" not in text


def test_a_missing_failed_attempt_is_stated(task: TaskRecord) -> None:
    assert "No failed attempt" in prompt(hint_messages("h1", task, None))


def test_a_very_long_issue_and_gold_patch_are_cut_to_fit_the_context() -> None:
    huge = build_task(patch="+x\n" * 20000, problem_statement="y" * 50000)
    text = prompt(hint_messages("h2", huge, None))
    assert len(text) < 40000
    assert "[truncated]" in text


def test_each_level_asks_for_its_own_content(task: TaskRecord) -> None:
    systems = [hint_messages(level, task, None)[0]["content"] for level in HINT_LEVELS]
    assert len(set(systems)) == 3
    assert "direction" in systems[0]
    assert "location" in systems[1]
    assert "behavior" in systems[2]
    assert all("600 characters" in system for system in systems)


def test_a_retry_shows_the_writer_why_the_last_hint_was_rejected(task: TaskRecord) -> None:
    messages = hint_messages("h2", task, None, rejected=[("Too much.", ["too_long"])])
    assert messages[-2] == {"role": "assistant", "content": "Too much."}
    assert messages[-1]["role"] == "user"
    assert "600 characters" in messages[-1]["content"]


def reply(text: str, finish: str = "stop") -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": text}, "finish_reason": finish}


def scripted_writer(
    *texts: str,
) -> tuple[Callable[[list[dict[str, str]]], dict[str, Any]], list[list[dict[str, str]]]]:
    calls: list[list[dict[str, str]]] = []
    answers = iter(texts)

    def write(messages: list[dict[str, str]]) -> dict[str, Any]:
        calls.append(messages)
        return reply(next(answers))

    return write, calls


def test_a_valid_first_attempt_is_kept(task: TaskRecord) -> None:
    write, calls = scripted_writer(CLEAN)
    record = write_hint("h2", task, failed(), write)
    assert record == HintRecord(task.instance_id, "h2", CLEAN, 1, ())
    assert len(calls) == 1


def test_a_rejected_hint_is_regenerated_with_the_reasons_up_to_three_attempts(
    task: TaskRecord,
) -> None:
    write, calls = scripted_writer("a" * 700, "```\nx\n```", CLEAN)
    record = write_hint("h2", task, failed(), write)
    assert (record.hint, record.attempts) == (CLEAN, 3)
    assert record.rejections == (("too_long",), ("code_fence",))
    assert len(calls) == 3
    assert [len(messages) for messages in calls] == [2, 4, 6]
    assert calls[2][-2]["content"] == "```\nx\n```"


def test_a_level_without_a_valid_hint_after_three_attempts_has_none(task: TaskRecord) -> None:
    write, calls = scripted_writer("a" * 700, "b" * 700, "Make test_flags_none pass.", CLEAN)
    record = write_hint("h2", task, failed(), write)
    assert record.hint is None
    assert record.attempts == 3
    assert record.rejections == (("too_long",), ("too_long",), ("hidden_test_name",))
    assert len(calls) == 3


def test_a_reply_cut_off_by_the_token_limit_is_a_rejected_attempt(task: TaskRecord) -> None:
    answers = iter([reply("Half a thou", "length"), reply(CLEAN)])
    record = write_hint("h2", task, failed(), lambda _: next(answers))
    assert (record.hint, record.attempts, record.rejections) == (CLEAN, 2, (("truncated",),))


def test_a_failing_server_call_is_an_error_not_a_rejection(task: TaskRecord) -> None:
    def broken(_: list[dict[str, str]]) -> dict[str, Any]:
        raise httpx.ConnectError("down")

    with pytest.raises(httpx.ConnectError):
        write_hint("h2", task, failed(), broken)


def test_every_level_gets_its_own_independent_attempts(task: TaskRecord) -> None:
    write, calls = scripted_writer(CLEAN, "a" * 700, "a" * 700, "a" * 700, CLEAN)
    records = write_hints(task, failed(), write)
    assert [(record.level, record.hint is not None) for record in records] == [
        ("h1", True),
        ("h2", False),
        ("h3", True),
    ]
    assert [record.attempts for record in records] == [1, 3, 1]
    assert "direction" in calls[0][0]["content"]
    assert "behavior" in calls[-1][0]["content"]


def test_hints_are_written_one_json_line_per_level_and_read_back(tmp_path: Path) -> None:
    records = [
        HintRecord("t1", "h1", CLEAN, 1, ()),
        HintRecord("t1", "h2", None, 3, (("too_long",), ("code_fence",), ("empty",))),
        HintRecord("t2", "h3", CLEAN, 2, (("truncated",),)),
    ]
    path = tmp_path / "hints.jsonl"
    write_hints_file(path, records)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[1] == {
        "instance_id": "t1",
        "level": "h2",
        "hint": None,
        "attempts": 3,
        "rejections": [["too_long"], ["code_fence"], ["empty"]],
    }
    assert read_hints(tmp_path) == {
        "t1": {"h1": CLEAN, "h2": None},
        "t2": {"h3": CLEAN},
    }


def test_there_are_no_hints_before_the_hints_stage_ran(tmp_path: Path) -> None:
    assert read_hints(tmp_path) == {}


def test_a_level_with_a_null_hint_has_no_samples() -> None:
    assert HINTED_SAMPLES == ("h1a", "h1b", "h2a", "h2b", "h3a", "h3b")
    assert hinted_samples({"h1": "x", "h2": None, "h3": "y"}) == ["h1a", "h1b", "h3a", "h3b"]
    assert hinted_samples({"h1": None, "h2": None, "h3": None}) == []
    assert hinted_samples({}) == []


@pytest.mark.parametrize(
    ("sample", "hinted", "unbounded", "level"),
    [
        ("bounded", False, False, None),
        ("u1", False, True, None),
        ("u12", False, True, None),
        ("h1a", True, False, "h1"),
        ("h3b", True, False, "h3"),
        ("u1.attempt1", False, False, None),
    ],
)
def test_sample_names_tell_hinted_from_unhinted_runs(
    sample: str, hinted: bool, unbounded: bool, level: str | None
) -> None:
    assert is_hinted(sample) is hinted
    assert is_unbounded(sample) is unbounded
    if level is not None:
        assert hint_level(sample) == level


def run(seconds: float, patch: str, *, resolved: bool = False) -> dict[str, Any]:
    return {
        "status": "rollout_done",
        "resolved": resolved,
        "cost": asdict(trace_cost([], 0, seconds)),
        "phase1": {"patch": patch},
        "verification": {
            "resolved": resolved,
            "failed_tests": ["t"],
            "log_tail": f"log of {seconds}",
        },
    }


def test_the_failed_attempt_is_the_cheapest_unbounded_run_with_a_patch() -> None:
    runs = {
        "bounded": run(5, "bounded patch"),
        "u1": run(300, "slow patch"),
        "u2": run(100, "fast patch"),
        "u3": run(10, ""),
        "h1a": run(1, "hinted patch"),
    }
    attempt = failed_attempt(runs)
    assert attempt is not None
    assert (attempt.sample, attempt.patch) == ("u2", "fast patch")
    assert attempt.verification["log_tail"] == "log of 100"


def test_without_any_patch_the_cheapest_unbounded_run_is_the_failed_attempt() -> None:
    attempt = failed_attempt({"u1": run(300, ""), "u2": run(100, "")})
    assert attempt is not None
    assert attempt.sample == "u2"


def test_without_unbounded_runs_there_is_no_failed_attempt() -> None:
    assert failed_attempt({"bounded": run(5, "x"), "h1a": run(1, "y")}) is None


def test_the_hint_writer_posts_a_thinking_request_at_temperature_0_2() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [reply(CLEAN)]})

    write = gemma_hint_writer(8601, transport=httpx.MockTransport(handler))
    messages = [{"role": "user", "content": "go"}]
    assert write(messages) == reply(CLEAN)
    (request,) = seen
    assert str(request.url) == "http://127.0.0.1:8601/v1/chat/completions"
    body = json.loads(request.content)
    assert body["model"] == "gemma-4-31b-it-qat-w4a16-ct"
    assert body["messages"] == messages
    assert body["temperature"] == 0.2
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["max_tokens"] >= 4096


def test_a_server_error_propagates_from_the_hint_writer() -> None:
    write = gemma_hint_writer(8601, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        write([{"role": "user", "content": "go"}])
