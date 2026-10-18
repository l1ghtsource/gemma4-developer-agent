import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.codex_capture import capture_rollout, filter_rows

PARENT = "synthetic-parent-thread"
AGENT_PATH = "/root/synthetic-fresh-solver"


def row(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"timestamp": "2026-10-18T00:00:00Z", "type": kind, "payload": payload}


def header() -> dict[str, Any]:
    return row(
        "session_meta",
        {
            "id": "synthetic-child-thread",
            "source": {
                "subagent": {
                    "thread_spawn": {
                        "parent_thread_id": PARENT,
                        "agent_path": AGENT_PATH,
                        "private_instructions": "EXCLUDED_SESSION_SPAWN_INSTRUCTIONS",
                    }
                }
            },
            "cli_version": "synthetic-version",
            "model_provider": "synthetic-provider",
            "base_instructions": {"text": "EXCLUDED_BASE_INSTRUCTIONS"},
            "cwd": "/EXCLUDED_INTERNAL_PATH",
        },
    )


def visible_message(channel: str = "commentary") -> dict[str, Any]:
    return row(
        "response_item",
        {
            "type": "message",
            "role": "assistant",
            "channel": channel,
            "content": [{"type": "output_text", "text": "Original observable rationale λ.\r\n"}],
        },
    )


def filter_control(rows: list[dict[str, Any]], *, complete: bool = False) -> dict[str, Any]:
    return filter_rows(
        rows,
        expected_parent_thread_id=PARENT,
        expected_agent_path=AGENT_PATH,
        complete=complete,
    )


def test_visible_assistant_and_tool_wire_are_preserved_whole_with_line_indices() -> None:
    wire = [
        visible_message(),
        visible_message("final"),
        row(
            "response_item",
            {"type": "function_call", "name": "sdk", "arguments": " {}\r\n", "call_id": "1"},
        ),
        row(
            "response_item",
            {"type": "function_call_output", "call_id": "1", "output": "Original λ.\r\n"},
        ),
        row(
            "response_item",
            {"type": "custom_tool_call", "name": "sdk", "input": "Original input", "call_id": "2"},
        ),
        row(
            "response_item",
            {"type": "custom_tool_call_output", "call_id": "2", "output": "Original result"},
        ),
    ]
    original = deepcopy(wire)
    captured = filter_control([header(), *wire])
    assert [item["line_index"] for item in captured["selected_events"]] == list(range(1, 8))
    assert [item["event"] for item in captured["selected_events"]][1:] == wire == original
    assert captured["source_rows_seen"] == 7
    assert captured["discarded_type_counts"] == {}
    assert filter_control([header(), *wire]) == captured


def test_hidden_reasoning_analysis_and_missing_channels_are_never_retained() -> None:
    rows = [
        header(),
        row(
            "response_item",
            {
                "type": "reasoning",
                "summary": [{"text": "EXCLUDED_REASONING"}],
                "encrypted_content": "EXCLUDED_ENCRYPTED",
            },
        ),
        row("event_msg", {"type": "agent_reasoning", "text": "EXCLUDED_AGENT_REASONING"}),
        visible_message("analysis"),
        row(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "EXCLUDED_MISSING_CHANNEL"}],
            },
        ),
        row(
            "response_item",
            {
                "type": "message",
                "role": "user",
                "channel": "final",
                "content": [{"type": "input_text", "text": "EXCLUDED_USER_PROMPT"}],
            },
        ),
        visible_message(),
    ]
    rows[3]["payload"]["content"][0]["text"] = "EXCLUDED_ANALYSIS"
    captured = filter_control(rows)
    assert "EXCLUDED" not in json.dumps(captured)
    assert [item["line_index"] for item in captured["selected_events"]] == [1, 7]
    assert captured["discarded_type_counts"]["response_item:reasoning"] == 1
    assert captured["discarded_type_counts"]["event_msg:agent_reasoning"] == 1
    assert captured["discarded_type_counts"]["response_item:message:assistant:analysis"] == 1
    assert captured["discarded_type_counts"]["response_item:message:assistant:missing_channel"] == 1


def test_excluded_reasoning_bodies_are_not_traversed_or_copied() -> None:
    class ForbiddenBody:
        def __deepcopy__(self, memo: dict[Any, Any]) -> Any:
            raise AssertionError("Excluded reasoning body was traversed")

    captured = filter_control(
        [header(), row("response_item", {"type": "reasoning", "summary": ForbiddenBody()})]
    )
    assert captured["discarded_type_counts"] == {"response_item:reasoning": 1}


def test_mixed_reasoning_block_is_quarantined_even_under_a_visible_message_channel() -> None:
    source = visible_message()
    source["payload"]["content"].append(
        {"type": "reasoning_text", "text": "EXCLUDED_MIXED_REASONING"}
    )
    captured = filter_control([header(), source])
    assert "EXCLUDED" not in json.dumps(captured)
    assert captured["discarded_type_counts"] == {"response_item:message:unexpected_fields": 1}


def test_session_turn_metadata_and_usage_exclude_instructions_and_account_limits() -> None:
    context = row(
        "turn_context",
        {
            "turn_id": "synthetic-turn",
            "model": "synthetic-model",
            "effort": "synthetic-effort",
            "developer_instructions": "EXCLUDED_DEVELOPER_INSTRUCTIONS",
            "base_instructions": "EXCLUDED_SYSTEM_INSTRUCTIONS",
        },
    )
    usage = row(
        "event_msg",
        {
            "type": "token_count",
            "info": {
                "total_token_usage": {
                    "input_tokens": 15,
                    "output_tokens": 7,
                    "reasoning_output_tokens": 4,
                    "total_tokens": 22,
                    "status": "reported",
                    "private_text": "EXCLUDED_USAGE_TEXT",
                },
                "last_token_usage": {"input_tokens": 5, "output_tokens": 2},
                "model_context_window": 999999,
            },
            "rate_limits": {"account": "EXCLUDED_ACCOUNT_LIMITS"},
        },
    )
    captured = filter_control([header(), context, usage])
    assert "EXCLUDED" not in json.dumps(captured)
    assert captured["selected_events"][1]["event"]["payload"] == {
        "turn_id": "synthetic-turn",
        "model": "synthetic-model",
        "effort": "synthetic-effort",
    }
    assert captured["latest_reported_token_usage"] == {
        "total_token_usage": {
            "input_tokens": 15,
            "output_tokens": 7,
            "reasoning_output_tokens": 4,
            "total_tokens": 22,
            "status": "reported",
        },
        "last_token_usage": {"input_tokens": 5, "output_tokens": 2},
    }
    assert "rate_limits" not in captured["selected_events"][2]["event"]["payload"]
    assert captured["latest_reported_token_usage"]["total_token_usage"]["total_tokens"] == 22


@pytest.mark.parametrize("change", ["parent", "path", "duplicate", "missing", "late_header"])
def test_wrong_or_ambiguous_session_links_are_rejected(change: str) -> None:
    first = header()
    rows = [first, visible_message()]
    if change == "parent":
        first["payload"]["source"]["subagent"]["thread_spawn"]["parent_thread_id"] = "other-parent"
    elif change == "path":
        first["payload"]["source"]["subagent"]["thread_spawn"]["agent_path"] = "/root/other-child"
    elif change == "duplicate":
        rows.append(header())
    elif change == "missing":
        rows = []
    else:
        rows.reverse()
    with pytest.raises(
        ValueError, match=r"expected parent|duplicate|verified session header|no verified"
    ):
        filter_control(rows)


def test_unknown_wire_types_and_unexpected_hidden_fields_are_only_counted() -> None:
    extra_message = visible_message()
    extra_message["payload"]["private_reasoning"] = "EXCLUDED_UNEXPECTED_REASONING"
    extra_tool = row(
        "response_item",
        {"type": "function_call", "name": "sdk", "analysis": "EXCLUDED_TOOL_REASONING"},
    )
    unknown = row("response_item", {"type": "unknown_wire", "content": "EXCLUDED_UNKNOWN_CONTENT"})
    captured = filter_control([header(), extra_message, extra_tool, unknown])
    assert "EXCLUDED" not in json.dumps(captured)
    assert len(captured["selected_events"]) == 1
    assert captured["discarded_type_counts"] == {
        "response_item:message:unexpected_fields": 1,
        "response_item:function_call:unexpected_fields": 1,
        "response_item:unknown_wire": 1,
    }


def test_capture_hashes_exact_one_supplied_file_and_preserves_physical_line_indices(
    tmp_path: Path,
) -> None:
    path = tmp_path / "known-own-child.jsonl"
    raw = json.dumps(header()).encode() + b"\n\n" + json.dumps(visible_message()).encode() + b"\n"
    path.write_bytes(raw)
    captured = capture_rollout(
        path, expected_parent_thread_id=PARENT, expected_agent_path=AGENT_PATH, complete=True
    )
    assert captured["source_file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert captured["source_snapshot_bytes"] == len(raw)
    assert captured["source_snapshot_stable"] is True
    assert captured["blank_lines"] == 1
    assert [item["line_index"] for item in captured["selected_events"]] == [1, 3]
    assert captured["owner_declared_complete"] is True
    for name in [
        "agent_done_independently_verified",
        "hidden_reasoning_exported",
        "native_reasoning_captured",
        "native_reasoning_quota_satisfied",
        "accepted",
        "training_qualified",
        "sft_export_allowed",
        "later_promotion_allowed",
    ]:
        assert captured[name] is False


def test_growing_file_partial_tail_remains_explicit_and_never_becomes_complete(
    tmp_path: Path,
) -> None:
    path = tmp_path / "known-own-child.jsonl"
    raw = json.dumps(header()).encode() + b'\n{"type":"response_item","payload":'
    path.write_bytes(raw)
    captured = capture_rollout(
        path, expected_parent_thread_id=PARENT, expected_agent_path=AGENT_PATH, complete=False
    )
    assert captured["incomplete_tail_lines"] == 1
    assert captured["owner_declared_complete"] is False
    assert captured["source_snapshot_stable"] is False
    assert captured["source_file_sha256"] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="incomplete or malformed"):
        capture_rollout(
            path, expected_parent_thread_id=PARENT, expected_agent_path=AGENT_PATH, complete=True
        )


def test_unreported_usage_remains_absent_instead_of_inventing_counts() -> None:
    captured = filter_control([header(), visible_message()], complete=True)
    assert captured["latest_reported_token_usage"] is None
    assert "api_requests" not in captured
    assert captured["source_authenticated"] is False
