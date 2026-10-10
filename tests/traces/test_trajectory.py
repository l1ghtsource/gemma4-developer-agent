from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import load_trajectory, message_text, parse_arguments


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
