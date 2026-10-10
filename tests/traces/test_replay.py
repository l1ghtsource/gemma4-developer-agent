import json

import pytest

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.replay import (
    FALLBACK_FINAL_TEXT,
    acceptance,
    action_failures,
    limit_failures,
    scripted_messages,
)
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory
from tests.traces.tool_results import (
    BUDGET_EXCEEDED,
    COMMAND_TIMEOUT,
    EDIT_MISS,
    argument_error,
    command_failed,
    command_ok,
    edit_ok,
    read_ok,
    submit_ok,
)

READ = ToolCall("c1", "read_file", {"filepath": "a.py"})
EDIT = ToolCall("c2", "edit_file", {"filepath": "a.py", "old_string": "x", "new_string": "y"})
STEPS = (Step("look", "", (READ,), ("1 x",)), Step("", "", (EDIT,), ("Edited.",)))
FITS = trace_cost([(8000, 500)] * 3, 2, 10.0, compacted=False)


def test_scripted_messages_rebuild_provider_replies() -> None:
    messages = scripted_messages(Trajectory("t", "s", STEPS, "", reasoning_key="reasoning"))
    assert messages[0]["reasoning"] == "look"
    assert "reasoning" not in messages[1]
    assert json.loads(messages[1]["tool_calls"][0]["function"]["arguments"]) == EDIT.arguments
    assert messages[-1] == {"role": "assistant", "content": FALLBACK_FINAL_TEXT}


def test_acceptance_requires_every_criterion() -> None:
    good = Trajectory("t", "s", STEPS, "Done.")
    assert acceptance(
        replay_complete=True, resolved=True, cost=FITS, trajectory=good, test_patch=""
    ).accepted
    blind = Trajectory("t", "s", STEPS[1:], "Done.")
    leaking = Trajectory(
        "t", "s", (Step("test_hidden passes", "", (READ,), ("1",)), *STEPS[1:]), "Done."
    )
    slow = trace_cost([(30000, 11000)], 2, 10.0, compacted=False)
    result = acceptance(
        replay_complete=False, resolved=False, cost=slow, trajectory=blind, test_patch=""
    )
    assert result.reasons == (
        "replay_failed",
        "verify_failed",
        "budget_l4_seconds",
        "budget_context",
        "edit_without_read",
    )
    leaked = acceptance(
        replay_complete=True,
        resolved=True,
        cost=FITS,
        trajectory=leaking,
        test_patch="+def test_hidden():\n",
    )
    assert leaked.reasons == ("hidden_test_mention",)


def test_acceptance_rejects_incomplete_usage_and_sampling_errors() -> None:
    good = Trajectory("t", "s", STEPS, "Done.")
    slow = trace_cost([(30000, 11000)], 2, 10.0, compacted=False)
    result = acceptance(
        replay_complete=True,
        resolved=True,
        cost=slow,
        trajectory=good,
        test_patch="",
        usage_complete=False,
        http_errors=("HTTP 500",),
    )
    assert not result.accepted
    assert result.reasons == (
        "budget_l4_seconds",
        "budget_context",
        "usage_incomplete",
        "http_sampling_error",
    )


def test_action_reasons_follow_the_other_reasons() -> None:
    blind = Trajectory("t", "s", STEPS[1:], "Done.")
    result = acceptance(
        replay_complete=True,
        resolved=False,
        cost=FITS,
        trajectory=blind,
        test_patch="",
        action_reasons=("action_failed:0:edit_file:FileEditError",),
    )
    assert not result.accepted
    assert result.reasons == (
        "verify_failed",
        "edit_without_read",
        "action_failed:0:edit_file:FileEditError",
    )


def run_of(*steps: tuple[ToolCall, str]) -> Trajectory:
    return Trajectory("t", "s", tuple(Step("", "", (c,), (o,)) for c, o in steps), "Done.")


RUN = ToolCall("c3", "run_command", {"command": "python repro.py"})
SUBMIT = ToolCall("c4", "submit_patch", {})
SOURCE = run_of(
    (READ, read_ok("a.py", "x\n")),
    (RUN, command_failed(1, stderr="AssertionError\n")),
    (EDIT, edit_ok("a.py")),
    (SUBMIT, submit_ok()),
)


def test_replayed_actions_that_behave_like_the_source_pass() -> None:
    assert action_failures(SOURCE, SOURCE) == []
    same_errors = run_of(
        (READ, read_ok("a.py", "x\n")),
        (RUN, command_failed(1, stderr="other output\n")),
        (EDIT, edit_ok("a.py")),
        (SUBMIT, ""),
    )
    assert action_failures(SOURCE, same_errors) == []


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        (
            [read_ok("a.py", "x\n"), command_ok(), EDIT_MISS, submit_ok()],
            ["action_failed:2:edit_file:FileEditError"],
        ),
        (
            [read_ok("a.py", "x\n"), COMMAND_TIMEOUT, edit_ok("a.py"), submit_ok()],
            ["action_failed:1:run_command:TimeoutExceeded"],
        ),
        (
            [read_ok("a.py", "x\n"), command_ok(), BUDGET_EXCEEDED, submit_ok()],
            ["action_failed:2:edit_file:BudgetExceeded"],
        ),
        (
            [argument_error("read_file", "filepath"), command_ok(), edit_ok("a.py"), submit_ok()],
            ["action_failed:0:read_file:ArgumentError"],
        ),
    ],
)
def test_replayed_results_with_new_errors_fail(results: list[str], expected: list[str]) -> None:
    replayed = run_of(*zip([READ, RUN, EDIT, SUBMIT], results, strict=True))
    assert action_failures(SOURCE, replayed) == expected


def test_limit_errors_fail_even_when_the_source_had_them() -> None:
    source = run_of((RUN, COMMAND_TIMEOUT), (EDIT, BUDGET_EXCEEDED))
    assert action_failures(source, source) == [
        "action_failed:0:run_command:TimeoutExceeded",
        "action_failed:1:edit_file:BudgetExceeded",
    ]
    assert limit_failures(source) == action_failures(source, source)
    assert limit_failures(SOURCE) == []


def test_missing_or_different_replayed_actions_mismatch() -> None:
    shorter = run_of((READ, read_ok("a.py", "x\n")), (RUN, command_ok()))
    assert action_failures(SOURCE, shorter) == ["action_mismatch:2"]
    other = run_of(
        (READ, read_ok("a.py", "x\n")),
        (ToolCall("c9", "read_file", {"filepath": "b.py"}), read_ok("b.py", "y\n")),
        (EDIT, edit_ok("a.py")),
        (SUBMIT, submit_ok()),
    )
    assert action_failures(SOURCE, other) == ["action_mismatch:1"]
