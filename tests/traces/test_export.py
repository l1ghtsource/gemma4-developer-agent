import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.export import EXPORT_FIELDS, export_row, final_conversation, package_digest


def test_final_conversation_is_the_last_agent_request_plus_reply(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    last = {"messages": [{"role": "user", "content": "task"}], "tools": tools}
    audit(
        tmp_path,
        [
            {"request": {"messages": []}, "message": {"role": "assistant", "content": "a"}},
            {"request": last, "message": {"role": "assistant", "content": "Done."}},
            {
                "request": {"messages": []},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "s"},
            },
        ],
    )
    messages, schemas = final_conversation(tmp_path)
    assert messages == [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "Done."},
    ]
    assert schemas == tools


def test_final_conversation_skips_null_choices(tmp_path: Path) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    good = {"messages": [{"role": "user", "content": "task"}], "tools": tools}

    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()

    requests = [
        {"request": good, "request_kind": "agent"},
        {"request": {"messages": []}, "request_kind": "agent"},
    ]
    responses = [
        {"request_number": 1, "choices": [{"message": {"role": "assistant", "content": "a"}}]},
        {"request_number": 2, "choices": None},
    ]

    (audit_dir / "http_requests.jsonl").write_text(
        "\n".join(json.dumps(r) for r in requests) + "\n"
    )
    (audit_dir / "http_responses.jsonl").write_text(
        "\n".join(json.dumps(r) for r in responses) + "\n"
    )

    messages, schemas = final_conversation(audit_dir)
    assert messages == [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "a"},
    ]
    assert schemas == tools


def test_final_conversation_keeps_one_uniform_assistant_shape(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    read = {
        "id": "chatcmpl-tool-1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"filepath": "a.py"}'},
    }
    served_turn = {
        "role": "assistant",
        "content": None,
        "reasoning": "Read the module first.",
        "reasoning_content": "Read the module first.",
        "tool_calls": [read],
        "refusal": None,
        "annotations": None,
        "audio": None,
        "function_call": None,
    }
    result = {
        "role": "tool",
        "tool_call_id": "chatcmpl-tool-1",
        "name": "read_file",
        "content": "x",
    }
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        served_turn,
        result,
        {"role": "assistant", "content": "", "reasoning": "Nothing to add.", "tool_calls": []},
    ]
    final_reply = {
        "role": "assistant",
        "content": "Done.",
        "reasoning": "The fix is in.",
        "refusal": None,
        "annotations": None,
        "audio": None,
        "function_call": None,
        "tool_calls": None,
        "thinking_blocks": None,
    }
    audit(tmp_path, [{"request": {"messages": history}, "message": final_reply}])
    messages, _ = final_conversation(tmp_path)
    assert messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "tool_calls": [read],
            "reasoning_content": "Read the module first.",
        },
        result,
        {"role": "assistant", "reasoning_content": "Nothing to add."},
        {"role": "assistant", "content": "Done.", "reasoning_content": "The fix is in."},
    ]


def test_export_row_enforces_the_schema() -> None:
    fields = {name: name for name in EXPORT_FIELDS}
    assert list(export_row(**fields)) == list(EXPORT_FIELDS)
    with pytest.raises(ValueError, match="missing"):
        export_row(task_id="t")


def test_package_digest_tracks_names_and_bytes(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("1")
    first = package_digest(tmp_path)
    (tmp_path / "a.txt").write_text("2")
    assert package_digest(tmp_path) != first
