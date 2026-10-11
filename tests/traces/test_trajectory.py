from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import (
    AGENT_KIND,
    SUMMARY_KIND,
    exchanges,
    load_trajectory,
    message_text,
    parse_arguments,
)

COMPACTED = Path(__file__).parent / "data" / "compacted_audit"


def call(identifier: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_load_trajectory_rebuilds_actions_and_results(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    system = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    read = call("c1", "read_file", '{"filepath": "a.py"}')
    edit = call("c2", "edit_file", '{"filepath": "a.py", "old_string": "x", "new_string": "y"}')
    submit = call("c3", "submit_patch", "{}")
    turn1 = {"role": "assistant", "content": None, "tool_calls": [read]}
    turn2 = {"role": "assistant", "content": None, "tool_calls": [edit]}
    turn3 = {"role": "assistant", "content": None, "tool_calls": [submit]}
    audit(
        tmp_path,
        [
            {"request": {"messages": system}, "message": {**turn1, "reasoning_content": "look"}},
            {
                "request": {
                    "messages": [
                        *system,
                        turn1,
                        {"role": "tool", "tool_call_id": "c1", "content": "1 x"},
                    ]
                },
                "message": {**turn2, "reasoning_content": "fix"},
            },
            {
                "request": {"messages": [{"role": "user", "content": "summary"}]},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "s"},
            },
            {
                "request": {
                    "messages": [
                        *system,
                        turn1,
                        turn2,
                        {
                            "role": "tool",
                            "tool_call_id": "c2",
                            "content": [{"type": "text", "text": "ok"}],
                        },
                    ]
                },
                "message": turn3,
            },
            {
                "request": {
                    "messages": [
                        *system,
                        turn3,
                        {"role": "tool", "tool_call_id": "c3", "content": "{}"},
                    ]
                },
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    trajectory = load_trajectory(tmp_path, "t", "u1")
    assert [step.tool_calls[0].name for step in trajectory.steps] == [
        "read_file",
        "edit_file",
        "submit_patch",
    ]
    assert [step.observations for step in trajectory.steps] == [("1 x",), ("ok",), ("{}",)]
    assert trajectory.steps[1].tool_calls[0].arguments["new_string"] == "y"
    assert trajectory.steps[0].reasoning == "look"
    assert trajectory.final_text == "Done."
    assert (trajectory.final_reasoning, trajectory.summary_reasonings) == ("", ("",))
    assert trajectory.compacted
    assert trajectory.usages == ((100, 10), (200, 10), (400, 10), (500, 10))
    assert trajectory.tool_names == ["read_file", "edit_file", "submit_patch"]


def test_reasoning_key_follows_the_server(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    audit(
        tmp_path,
        [
            {
                "request": {"messages": []},
                "message": {
                    "role": "assistant",
                    "reasoning": "r",
                    "tool_calls": [call("c1", "get_status", "{}")],
                },
            },
            {
                "request": {"messages": [{"role": "tool", "tool_call_id": "c1", "content": "s"}]},
                "message": {"role": "assistant", "content": "end"},
            },
        ],
    )
    trajectory = load_trajectory(tmp_path, "t", "s")
    assert (trajectory.reasoning_key, trajectory.steps[0].reasoning) == ("reasoning", "r")


def test_message_helpers_tolerate_provider_shapes() -> None:
    assert message_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"
    assert message_text(None) == ""
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("not json") == {"_raw": "not json"}
    assert parse_arguments({"a": 1}) == {"a": 1}


def test_exchanges_mark_summarization_requests() -> None:
    kinds = [item.kind for item in exchanges(COMPACTED)]
    assert kinds == [AGENT_KIND] * 11 + [SUMMARY_KIND] + [AGENT_KIND] * 2


def test_a_compacted_run_keeps_every_step_and_its_results() -> None:
    trajectory = load_trajectory(COMPACTED, "aaugustin__websockets-543", "u1")
    assert len(trajectory.steps) == 12
    assert trajectory.tool_names[-1] == "submit_patch"
    assert all(all(result for result in step.observations) for step in trajectory.steps)
    assert len(trajectory.usages) == 13
    assert trajectory.compacted
    assert len(trajectory.summaries) == 1
    assert trajectory.summaries[0].startswith("The conversation focuses on implementing support")


def test_a_compacted_run_keeps_the_reasoning_of_its_summary_and_final_reply() -> None:
    trajectory = load_trajectory(COMPACTED, "aaugustin__websockets-543", "u1")
    (reasoning,) = trajectory.summary_reasonings
    assert reasoning.startswith("The user wants a summary of the conversation history")
    assert trajectory.final_reasoning == "The patch has been submitted successfully.\n"


def test_summaries_are_read_from_synthetic_audits(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    read = call("c1", "read_file", "{}")
    audit(
        tmp_path,
        [
            {"request": {"messages": []}, "message": {"role": "assistant", "tool_calls": [read]}},
            {
                "request": {"messages": [{"role": "user", "content": "summarize"}]},
                "kind": "official_compaction",
                "message": {
                    "role": "assistant",
                    "content": "Short summary.",
                    "reasoning_content": "Keep it short.",
                },
            },
            {
                "request": {"messages": [{"role": "tool", "tool_call_id": "c1", "content": "x"}]},
                "message": {"role": "assistant", "content": "Done.", "reasoning": "All read."},
            },
        ],
    )
    trajectory = load_trajectory(tmp_path, "t", "s")
    assert trajectory.summaries == ("Short summary.",)
    assert trajectory.summary_reasonings == ("Keep it short.",)
    assert trajectory.final_reasoning == "All read."
    assert len(trajectory.usages) == 2
