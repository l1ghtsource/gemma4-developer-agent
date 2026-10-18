import hashlib
import json
import os
import re
import stat
from collections import Counter
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

_WIRE_TYPES = frozenset(
    {"function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output"}
)
_USAGE_KEYS = frozenset(
    {
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
        "total_tokens",
        "status",
    }
)
_MESSAGE_KEYS = frozenset(
    {"type", "role", "channel", "content", "id", "end_turn", "recipient", "phase"}
)
_TOOL_KEYS = frozenset(
    {
        "type",
        "name",
        "arguments",
        "call_id",
        "id",
        "status",
        "input",
        "output",
        "namespace",
        "format",
    }
)


def _sha(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _label(value: Any) -> str:
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_]{1,64}", value)
        else "unknown"
    )


def _envelope(row: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    result = {"type": row["type"], "payload": payload}
    if isinstance(row.get("timestamp"), str):
        result["timestamp"] = row["timestamp"]
    return result


def _visible_content(payload: dict[str, Any]) -> bool:
    content = payload.get("content")
    return isinstance(content, list) and all(
        isinstance(block, dict)
        and block.get("type") == "output_text"
        and isinstance(block.get("text"), str)
        and set(block) <= {"type", "text", "annotations"}
        for block in content
    )


def _session_header(
    row: dict[str, Any], *, expected_parent_thread_id: str, expected_agent_path: str
) -> dict[str, Any]:
    payload = row.get("payload")
    if not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
        raise ValueError("Rollout session header has no original session ID")
    source = payload.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
    if (
        not isinstance(spawn, dict)
        or spawn.get("parent_thread_id") != expected_parent_thread_id
        or spawn.get("agent_path") != expected_agent_path
    ):
        raise ValueError("Rollout does not have the exact expected parent and agent path")
    selected = {
        key: deepcopy(payload[key])
        for key in ["id", "cli_version", "model_provider"]
        if key in payload and isinstance(payload[key], str)
    }
    selected["source"] = {
        "subagent": {
            "thread_spawn": {
                "parent_thread_id": spawn["parent_thread_id"],
                "agent_path": spawn["agent_path"],
            }
        }
    }
    return _envelope(row, selected)


def _usage(payload: dict[str, Any]) -> dict[str, Any]:
    info = payload.get("info")
    selected: dict[str, Any] = {}
    if isinstance(info, dict):
        for key in ["total_token_usage", "last_token_usage"]:
            original = info.get(key)
            if original is None and key in info:
                selected[key] = None
            elif isinstance(original, dict):
                selected[key] = {
                    name: deepcopy(value)
                    for name, value in original.items()
                    if name in _USAGE_KEYS
                    and (
                        (type(value) is int and value >= 0)
                        or value is None
                        or (name == "status" and isinstance(value, str))
                    )
                }
    return {"type": "token_count", "info": selected}


def _filter_indexed_rows(
    rows: Iterable[tuple[int, dict[str, Any]]],
    *,
    expected_parent_thread_id: str,
    expected_agent_path: str,
    complete: bool,
) -> dict[str, Any]:
    if not expected_parent_thread_id.strip() or not expected_agent_path.strip():
        raise ValueError("Exact parent and agent path are required")
    if type(complete) is not bool:
        raise ValueError("Completion must be an explicit owner declaration")
    header = None
    selected = []
    discarded: Counter[str] = Counter()
    latest_usage = None
    count = 0
    for line_index, row in rows:
        count += 1
        if not isinstance(row, dict):
            raise ValueError("Rollout rows must be JSON objects")
        row_type = row.get("type")
        if row_type == "session_meta":
            if header is not None:
                raise ValueError("Rollout contains duplicate session headers")
            event = _session_header(
                row,
                expected_parent_thread_id=expected_parent_thread_id,
                expected_agent_path=expected_agent_path,
            )
            header = event["payload"]
            projection = "session_routing_metadata_subset_v1"
        else:
            if header is None:
                raise ValueError("Rollout events precede the verified session header")
            payload = row.get("payload")
            if not isinstance(payload, dict):
                discarded[_label(row_type) + ":non_object_payload"] += 1
                continue
            payload_type = payload.get("type")
            if row_type == "turn_context":
                event = _envelope(
                    row,
                    {
                        key: deepcopy(payload[key])
                        for key in ["id", "turn_id", "thread_id", "session_id", "model", "effort"]
                        if key in payload
                        and (isinstance(payload[key], str) or payload[key] is None)
                    },
                )
                projection = "turn_identity_model_effort_subset_v1"
            elif row_type == "response_item" and payload_type == "message":
                role = payload.get("role")
                channel = payload.get("channel")
                if (
                    role != "assistant"
                    or not isinstance(channel, str)
                    or channel not in {"commentary", "final"}
                ):
                    discarded[
                        "response_item:message:"
                        + _label(role)
                        + ":"
                        + ("missing_channel" if channel is None else _label(channel))
                    ] += 1
                    continue
                if (
                    not set(row) <= {"timestamp", "type", "payload"}
                    or not set(payload) <= _MESSAGE_KEYS
                    or not _visible_content(payload)
                ):
                    discarded["response_item:message:unexpected_fields"] += 1
                    continue
                event = deepcopy(row)
                projection = "original_visible_assistant_message"
            elif (
                row_type == "response_item"
                and isinstance(payload_type, str)
                and payload_type in _WIRE_TYPES
            ):
                if (
                    not set(row) <= {"timestamp", "type", "payload"}
                    or not set(payload) <= _TOOL_KEYS
                ):
                    discarded["response_item:" + payload_type + ":unexpected_fields"] += 1
                    continue
                event = deepcopy(row)
                projection = "original_visible_tool_wire"
            elif row_type == "event_msg" and payload_type == "token_count":
                event = _envelope(row, _usage(payload))
                latest_usage = deepcopy(event["payload"]["info"])
                projection = "reported_token_usage_only_v1"
            else:
                discarded[_label(row_type) + ":" + _label(payload_type)] += 1
                continue
        selected.append(
            {
                "line_index": line_index,
                "projection": projection,
                "selected_event_sha256": _sha(event),
                "event": event,
            }
        )
    if header is None:
        raise ValueError("Rollout has no verified session header")
    return {
        "schema_version": "codex_visible_rollout_capture_v1",
        "session": header,
        "expected_parent_thread_id": expected_parent_thread_id,
        "expected_agent_path": expected_agent_path,
        "owner_declared_complete": complete,
        "agent_done_independently_verified": False,
        "source_rows_seen": count,
        "selected_events": selected,
        "selected_events_sha256": _sha(selected),
        "selected_event_digest_scope": "Canonical JSON of each selected event; original visible wire objects stay unchanged",
        "discarded_type_counts": dict(sorted(discarded.items())),
        "latest_reported_token_usage": latest_usage,
        "usage_scope": "Original reported numbers only; no inferred API request count or price",
        "hidden_reasoning_exported": False,
        "native_reasoning_captured": False,
        "native_reasoning_quota_satisfied": False,
        "source_authenticated": False,
        "accepted": False,
        "training_qualified": False,
        "sft_export_allowed": False,
        "later_promotion_allowed": False,
    }


def filter_rows(
    rows: Iterable[dict[str, Any]],
    *,
    expected_parent_thread_id: str,
    expected_agent_path: str,
    complete: bool = False,
) -> dict[str, Any]:
    """Route supplied rows by type/channel; excluded reasoning bodies are never copied or summarized."""
    return _filter_indexed_rows(
        enumerate(rows, start=1),
        expected_parent_thread_id=expected_parent_thread_id,
        expected_agent_path=expected_agent_path,
        complete=complete,
    )


def capture_rollout(
    path: Path,
    *,
    expected_parent_thread_id: str,
    expected_agent_path: str,
    complete: bool = False,
) -> dict[str, Any]:
    """Read one owner-supplied child file, hash its snapshot and return only visible allowed fields."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    digest = hashlib.sha256()
    counters = {"bytes_read": 0, "blank_lines": 0, "incomplete_tail_lines": 0}
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Rollout path must be one regular owner-supplied file")

        def rows() -> Iterable[tuple[int, dict[str, Any]]]:
            for line_index, raw in enumerate(stream, start=1):
                digest.update(raw)
                counters["bytes_read"] += len(raw)
                if not raw.strip():
                    counters["blank_lines"] += 1
                    continue
                try:
                    row = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if not complete and not raw.endswith(b"\n"):
                        counters["incomplete_tail_lines"] += 1
                        continue
                    raise ValueError(
                        "Rollout contains an incomplete or malformed JSONL row"
                    ) from None
                yield line_index, row

        result = _filter_indexed_rows(
            rows(),
            expected_parent_thread_id=expected_parent_thread_id,
            expected_agent_path=expected_agent_path,
            complete=complete,
        )
        after = os.fstat(stream.fileno())
    current = path.lstat()
    stable = (
        before.st_ino == after.st_ino == current.st_ino
        and before.st_dev == after.st_dev == current.st_dev
        and before.st_size == after.st_size == current.st_size == counters["bytes_read"]
        and before.st_mtime_ns == after.st_mtime_ns == current.st_mtime_ns
        and not counters["incomplete_tail_lines"]
    )
    if complete and not stable:
        raise ValueError("Owner-declared complete rollout changed during capture")
    return {
        **result,
        "source_file": str(path),
        "source_file_sha256": digest.hexdigest(),
        "source_file_sha256_scope": "Exact bytes read from this file snapshot, including excluded rows",
        "source_snapshot_stable": stable,
        "source_snapshot_bytes": counters["bytes_read"],
        "blank_lines": counters["blank_lines"],
        "incomplete_tail_lines": counters["incomplete_tail_lines"],
    }
