import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.export import (
    EXPORT_FIELDS,
    conversation_rows,
    export_row,
    package_digest,
    row_text,
    trained_text,
)

COMPACTED = Path(__file__).parent / "data" / "compacted_audit"
ALLOWED_ASSISTANT_KEYS = {"role", "content", "tool_calls", "reasoning_content"}


def test_a_compacted_run_splits_into_segments_and_a_summary() -> None:
    rows = conversation_rows(COMPACTED)
    assert [(r["row_kind"], r["segment"], r["loss_from"], len(r["messages"])) for r in rows] == [
        ("agent", 0, 2, 23),
        ("summary", 0, 1, 2),
        ("agent", 1, 8, 11),
    ]
    assert rows[1]["tools"] == []
    assert rows[0]["tools"]
    assert rows[2]["tools"]
    assert rows[1]["messages"][1]["content"].startswith("The conversation focuses")
    for row in rows:
        assert row["messages"][row["loss_from"]]["role"] == "assistant"
        for message in row["messages"]:
            if message["role"] == "assistant":
                assert set(message) <= ALLOWED_ASSISTANT_KEYS


def test_a_run_without_compaction_gives_one_agent_row(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    last = {
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}],
        "tools": tools,
    }
    audit(
        tmp_path,
        [
            {"request": {"messages": []}, "message": {"role": "assistant", "content": "a"}},
            {
                "request": last,
                "message": {"role": "assistant", "content": "Done.", "refusal": None},
            },
        ],
    )
    [row] = conversation_rows(tmp_path)
    assert (row["row_kind"], row["segment"], row["loss_from"], row["tools"]) == (
        "agent",
        0,
        2,
        tools,
    )
    assert row["messages"][-1] == {"role": "assistant", "content": "Done."}


def test_two_compactions_alternate_segments_and_summaries(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    def agent(history: list[dict[str, Any]], text: str) -> dict[str, Any]:
        return {"request": {"messages": history}, "message": {"role": "assistant", "content": text}}

    def summary(text: str) -> dict[str, Any]:
        return {
            "request": {"messages": [{"role": "user", "content": "summarize"}]},
            "kind": "official_compaction",
            "message": {"role": "assistant", "content": text},
        }

    user = {"role": "user", "content": "task"}
    audit(
        tmp_path,
        [
            agent([user], "a"),
            summary("S1"),
            agent([user, {"role": "assistant", "content": "a"}], "b"),
            summary("S2"),
            agent([user, {"role": "assistant", "content": "b"}], "c"),
        ],
    )
    rows = conversation_rows(tmp_path)
    assert [(r["row_kind"], r["segment"], r["loss_from"]) for r in rows] == [
        ("agent", 0, 1),
        ("summary", 0, 1),
        ("agent", 1, 2),
        ("summary", 1, 1),
        ("agent", 2, 2),
    ]


def test_a_final_segment_with_only_the_final_reply_starts_loss_at_it(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    user = {"role": "user", "content": "task"}
    retained = {"role": "assistant", "content": "a"}
    audit(
        tmp_path,
        [
            {"request": {"messages": [user]}, "message": retained},
            {
                "request": {"messages": [{"role": "user", "content": "summarize"}]},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "S"},
            },
            {
                "request": {"messages": [user, retained]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    final = conversation_rows(tmp_path)[-1]
    assert final["loss_from"] == len(final["messages"]) - 1


def test_a_failed_summarization_request_does_not_merge_two_segments(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    user = {"role": "user", "content": "task"}
    reply = {"role": "assistant", "content": "a"}
    audit(
        tmp_path,
        [
            {"request": {"messages": [user]}, "message": reply},
            {
                "request": {"messages": [user, reply]},
                "kind": "official_compaction",
                "message": {"role": "assistant", "content": "S"},
            },
            {
                "request": {"messages": [{"role": "user", "content": "S"}]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    responses = tmp_path / "http_responses.jsonl"
    lines = [json.loads(line) for line in responses.read_text().splitlines()]
    lines[1]["choices"] = None
    responses.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError, match="not one growing context"):
        conversation_rows(tmp_path)


def test_a_segment_whose_later_request_drops_a_message_is_refused(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    system = {"role": "system", "content": "s"}
    user = {"role": "user", "content": "task"}
    reply = {"role": "assistant", "content": "a"}
    audit(
        tmp_path,
        [
            {"request": {"messages": [system, user]}, "message": reply},
            {
                "request": {"messages": [user, reply]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    with pytest.raises(ValueError, match="not one growing context"):
        conversation_rows(tmp_path)


def test_unanswered_requests_are_skipped(tmp_path: Path) -> None:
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

    [row] = conversation_rows(audit_dir)
    assert row["messages"] == [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "a"},
    ]
    assert row["tools"] == tools


def test_assistant_turns_keep_one_uniform_shape(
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
    [row] = conversation_rows(tmp_path)
    assert row["messages"] == [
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


def test_trained_text_is_the_content_and_reasoning_from_loss_from_on() -> None:
    row = {
        "loss_from": 2,
        "messages": [
            {"role": "user", "content": "context test_flags_none"},
            {"role": "assistant", "content": "retained", "reasoning_content": "earlier"},
            {"role": "assistant", "reasoning_content": "think", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "result"},
            {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
        ],
    }
    assert trained_text(row).split() == ["think", "Done."]


def test_the_trained_text_of_a_summary_row_includes_its_reasoning() -> None:
    summary = conversation_rows(COMPACTED)[1]
    text = trained_text(summary)
    assert "The user wants a summary of the conversation history" in text
    assert "The conversation focuses" in text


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


def test_row_text_covers_content_reasoning_and_tool_call_arguments() -> None:
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "the task"}]},
            {
                "role": "assistant",
                "reasoning_content": "my thought",
                "tool_calls": [
                    {"function": {"name": "run_command", "arguments": '{"command": "ls"}'}}
                ],
            },
            {"role": "tool", "content": "listing"},
        ]
    }
    text = row_text(row)
    for part in ("the task", "my thought", '{"command": "ls"}', "listing"):
        assert part in text
