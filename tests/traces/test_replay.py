import json

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.replay import FALLBACK_FINAL_TEXT, acceptance, scripted_messages
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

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
