from pathlib import Path

import pytest

from gemma4_agent.traces.hints import hint_only_tokens, leakage_reasons, refers_to_hint
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory, load_trajectory
from tests.traces.tool_results import command_ok, read_ok

COMPACTED = Path(__file__).parent / "data" / "compacted_audit"

ISSUE = "Flags should return None for missing attributes in the core module."
HINT = "Check how flush_buffer is called before the stream closes."


def step(
    thought: str = "",
    command: str = "ls",
    observation: str = "",
    content: str = "",
    arguments: dict[str, str] | None = None,
) -> Step:
    call = ToolCall("c", "run_command", arguments or {"command": command})
    return Step(thought, content, (call,), (command_ok(observation),))


def run(
    *steps: Step,
    final: str = "Done.",
    final_reasoning: str = "",
    summaries: tuple[str, ...] = (),
    summary_reasonings: tuple[str, ...] = (),
) -> Trajectory:
    return Trajectory(
        "t",
        "h1a",
        steps,
        final,
        final_reasoning=final_reasoning,
        summaries=summaries,
        summary_reasonings=summary_reasonings,
    )


def leaks(trajectory: Trajectory, hint: str = HINT) -> list[str]:
    return leakage_reasons(trajectory, hint, ISSUE)


def test_hint_only_tokens_are_the_code_like_tokens_missing_from_the_issue() -> None:
    tokens = hint_only_tokens("Fix flush_buffer and `Flags` in core.py", ISSUE)
    assert tokens == {"flush_buffer", "core.py"}


def test_hint_only_tokens_use_a_substring_check_against_the_issue() -> None:
    # "core.py" is not in the issue, "Flags" is, and "attributes" contains the name "attribute".
    assert hint_only_tokens("See `attribute` and `Flags` and `core.py`", ISSUE) == {"core.py"}


def test_plain_english_words_are_never_hint_tokens() -> None:
    assert hint_only_tokens("Then return True from self, handling frames.", ISSUE) == set()


FRAMES_ISSUE = "Fix the frame handling in the connection when the close handshake times out."
PROSE_HINTS = [
    "The attempt only patches the symptom. The close handshake must be completed before the "
    "transport is closed, otherwise pending frames are lost.",
    "The attempt changes the wrong place and never handles the case of missing keys in the "
    "connection state.",
]


@pytest.mark.parametrize("hint", PROSE_HINTS)
def test_a_plain_prose_hint_does_not_reject_a_real_trajectory_on_ordinary_words(hint: str) -> None:
    # With every long word as a token, "frames" and "handles" were leaks at steps 0 and 2.
    real = load_trajectory(COMPACTED, "t", "s")
    assert "frames" in real.steps[0].reasoning
    assert leakage_reasons(real, hint, FRAMES_ISSUE) == []


def test_a_backticked_name_in_the_hint_is_a_leak_on_a_real_trajectory() -> None:
    real = load_trajectory(COMPACTED, "t", "s")
    hint = "The attempt skips `frames` when the close handshake is pending."
    assert leakage_reasons(real, hint, FRAMES_ISSUE) == ["hint_leak_token:step0:frames"]


@pytest.mark.parametrize(
    ("hint", "thought"),
    [
        ("Look at `frames` first.", "Check the frames."),
        ("Check frames_count in the loop.", "The frames_count looks off."),
        ("See Frames.load for details.", "Start from Frames.load."),
        ("The attempt never calls reset() on close.", "Find where reset is defined."),
    ],
)
def test_a_code_like_hint_token_in_a_thought_before_any_observation_is_a_leak(
    hint: str, thought: str
) -> None:
    reasons = leakage_reasons(run(step(thought)), hint, ISSUE)
    assert len(reasons) == 1
    assert reasons[0].startswith("hint_leak_token:step0:")


def test_a_leaked_name_must_match_with_identifier_boundaries_and_case() -> None:
    hint = "Look at `frames` first."
    for thought in ("The frames_count and subframes differ.", "Check Frames.", "frames2 is new."):
        assert leakage_reasons(run(step(thought)), hint, ISSUE) == []
    assert leakage_reasons(run(step("(frames)")), hint, ISSUE) == ["hint_leak_token:step0:frames"]


@pytest.mark.parametrize("hint", ["Return `None` and not a `dict`.", "Never `raise` or `print`."])
def test_a_keyword_or_builtin_in_backticks_is_ignored(hint: str) -> None:
    thought = "I will return None, build a dict, raise an error and print it."
    assert leakage_reasons(run(step(thought)), hint, ISSUE) == []


def test_a_name_in_a_dotted_hint_name_is_matched_alone_only_if_it_is_code_like() -> None:
    plain = "Look at Flags.__getattr__ again."
    assert leakage_reasons(run(step("Flags are fine.")), plain, "Fix it.") == []
    assert leakage_reasons(run(step("Try __getattr__.")), plain, "Fix it.") == [
        "hint_leak_token:step0:__getattr__"
    ]


def test_a_trajectory_without_hint_tokens_before_observations_is_clean() -> None:
    clean = run(
        step("I will list the files.", "ls", "core.py"),
        step("Now I read the module.", "cat core.py", "def flush_buffer(): pass"),
        step("flush_buffer is the function to change.", "grep flush_buffer core.py"),
    )
    assert leaks(clean) == []


def test_a_hint_token_in_a_thought_before_it_shows_up_in_an_observation_is_a_leak() -> None:
    leaking = run(step("The bug is in flush_buffer, I am sure."))
    assert leaks(leaking) == ["hint_leak_token:step0:flush_buffer"]


def test_the_step_index_names_the_first_leaking_step() -> None:
    leaking = run(step("Look around.", "ls", "a.py"), step("Try flush_buffer next."))
    assert leaks(leaking) == ["hint_leak_token:step1:flush_buffer"]


def test_a_token_in_the_same_step_as_its_first_observation_is_still_a_leak() -> None:
    # The thought and the action come before the result of that very step.
    leaking = run(step("Read flush_buffer.", "cat core.py", "def flush_buffer(): pass"))
    assert leaks(leaking) == ["hint_leak_token:step0:flush_buffer"]


def test_a_token_first_seen_in_an_observation_may_be_used_afterwards() -> None:
    legitimate = run(
        step("Search the sources.", "grep -rn flush core/", "core.py: def flush_buffer(self):"),
        step("flush_buffer looks relevant.", "sed -n 1,20p core.py"),
    )
    assert leaks(legitimate) == []


def test_tokens_in_a_decoded_json_observation_count_as_seen() -> None:
    # The escaped newline must not glue "n" to the next identifier.
    seen = run(
        Step(
            "Read it.",
            "",
            (ToolCall("c", "read_file", {"filepath": "core.py"}),),
            (read_ok("core.py", "x = 1\nflush_buffer()\n"),),
        ),
        step("flush_buffer is it.", "ls"),
    )
    assert leaks(seen) == []


def test_a_hint_token_in_tool_call_arguments_before_any_observation_is_a_leak() -> None:
    leaking = run(step("Search.", 'grep -rn "flush_buffer" .'))
    assert leaks(leaking) == ["hint_leak_token:step0:flush_buffer"]


def test_tool_call_arguments_after_an_observation_showed_the_token_are_clean() -> None:
    legitimate = run(
        step("Search.", "grep -rn flush .", "core.py:3: flush_buffer"),
        step("Open it.", 'grep -n "flush_buffer" core.py'),
    )
    assert leaks(legitimate) == []


def test_every_argument_value_is_checked() -> None:
    edit = ToolCall(
        "c",
        "edit_file",
        {"filepath": "core.py", "old_string": "pass", "new_string": "flush_buffer"},
    )
    leaking = run(Step("", "", (edit,), ("{}",)))
    assert leaks(leaking) == ["hint_leak_token:step0:flush_buffer"]


def test_a_hint_token_in_the_reply_content_is_a_leak() -> None:
    leaking = run(step("Thinking.", "ls", "", content="I will fix flush_buffer."))
    assert leaks(leaking) == ["hint_leak_token:step0:flush_buffer"]


def test_a_token_in_the_issue_is_never_a_hint_token() -> None:
    hint = "The `Flags` are the problem."
    assert leakage_reasons(run(step("Think about Flags.")), hint, ISSUE) == []


def test_the_final_text_and_reasoning_may_use_tokens_seen_during_the_run() -> None:
    seen = run(step("Read.", "ls", "flush_buffer.py"), final="Fixed flush_buffer.")
    assert leaks(seen) == []
    never = run(step("Read.", "ls", "a.py"), final="Fixed flush_buffer.")
    assert leaks(never) == ["hint_leak_token:final:flush_buffer"]
    reasoning = run(step("Read.", "ls", "a.py"), final_reasoning="It was flush_buffer.")
    assert leaks(reasoning) == ["hint_leak_token:final:flush_buffer"]


def test_a_summary_with_a_token_no_observation_showed_is_a_leak() -> None:
    plain = run(step("Read.", "ls", "a.py"))
    summarized = run(step("Read.", "ls", "a.py"), summaries=("The agent found flush_buffer.",))
    assert leaks(plain) == []
    assert leaks(summarized) == ["hint_leak_token:summary:flush_buffer"]
    reasoned = run(step("Read.", "ls", "a.py"), summary_reasonings=("Recall flush_buffer.",))
    assert leaks(reasoned) == ["hint_leak_token:summary:flush_buffer"]


def test_a_summary_may_repeat_what_an_observation_showed() -> None:
    seen = run(
        step("Read.", "ls", "flush_buffer.py"), summaries=("The agent opened flush_buffer.py.",)
    )
    assert leaks(seen) == []


@pytest.mark.parametrize(
    "text",
    [
        "The hint says to look at the buffer.",
        "THE HINT is clear.",
        "As the Hints section suggests, change it.",
        "## Hints: look at the buffer",
        "I did as hinted.",
        "Using the provided hint, I edit it.",
        "the hints point to the buffer",
    ],
)
def test_a_reference_to_the_hint_is_a_leak(text: str) -> None:
    assert refers_to_hint(text)
    assert leaks(run(step(text))) == ["hint_leak_reference:step0"]


@pytest.mark.parametrize(
    "text",
    [
        "Add type hints to the signature.",
        "The Type Hints section of the docs mentions it.",
        "Python type hints are optional here.",
        "I will hint at the buffer in a comment.",
        "Nothing to see here.",
    ],
)
def test_python_type_hints_are_not_a_reference_to_the_hint(text: str) -> None:
    assert not refers_to_hint(text)
    assert leaks(run(step(text))) == []


def test_references_count_in_replies_final_texts_and_summaries() -> None:
    assert leaks(run(step("ok", content="Following the hint."))) == ["hint_leak_reference:step0"]
    assert leaks(run(step("ok"), final="Done as hinted.")) == ["hint_leak_reference:final"]
    assert leaks(run(step("ok"), final_reasoning="The hint helped.")) == [
        "hint_leak_reference:final"
    ]
    assert leaks(run(step("ok"), summaries=("The hint was used.",))) == [
        "hint_leak_reference:summary"
    ]


def test_a_command_may_search_for_the_word_hint() -> None:
    assert leaks(run(step("Search.", 'grep -rn "the hint" docs/'))) == []


def test_a_trajectory_can_leak_tokens_and_refer_to_the_hint() -> None:
    both = run(step("The hint says flush_buffer."))
    assert leaks(both) == [
        "hint_leak_token:step0:flush_buffer",
        "hint_leak_reference:step0",
    ]


def test_without_a_hint_nothing_is_checked() -> None:
    assert leakage_reasons(run(step("The hint says flush_buffer.")), "", ISSUE) == []
