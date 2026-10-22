import hashlib
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import AGENT_KIND, Exchange, exchanges, message_text

EXPORT_FIELDS = (
    "task_id",
    "source_dataset",
    "dataset_revision",
    "image_digest",
    "package_sha256",
    "teacher",
    "sample_id",
    "compression_level",
    "row_kind",
    "segment",
    "loss_from",
    "messages",
    "tools",
    "l4_seconds_before",
    "l4_seconds_after",
    "tool_calls",
    "turns",
    "summaries",
    "peak_prompt_tokens",
)


def uniform_message(message: dict[str, Any]) -> dict[str, Any]:
    """Assistant turns keep role, content, tool calls and one reasoning key; others stay as is."""
    if message.get("role") != "assistant":
        return message
    uniform: dict[str, Any] = {"role": "assistant"}
    if message.get("content") not in (None, ""):
        uniform["content"] = message["content"]
    if message.get("tool_calls"):
        uniform["tool_calls"] = message["tool_calls"]
    if reasoning := message.get("reasoning_content") or message.get("reasoning"):
        uniform["reasoning_content"] = reasoning
    return uniform


def _row(
    kind: str, segment: int, loss_from: int, messages: list[dict[str, Any]], tools: list[Any]
) -> dict[str, Any]:
    return {
        "row_kind": kind,
        "segment": segment,
        "loss_from": loss_from,
        "messages": [uniform_message(message) for message in messages],
        "tools": tools,
    }


def _with_reply(item: Exchange) -> list[dict[str, Any]]:
    return [*item.request["messages"], item.response["choices"][0]["message"]]


def _agent_row(segment: int, first: dict[str, Any], last: Exchange) -> dict[str, Any]:
    """The segment's last request plus its reply; loss starts at the first message it generated."""
    if last.request["messages"][: len(first["messages"])] != first["messages"]:
        raise ValueError(
            f"Segment {segment} is not one growing context: its last request does not extend "
            "its first (a failed summarization request or a rewritten history)"
        )
    messages = _with_reply(last)
    retained = sum(item.get("role") == "assistant" for item in first["messages"])
    generated = [index for index, item in enumerate(messages) if item.get("role") == "assistant"]
    return _row(
        "agent", segment, generated[retained], messages, list(last.request.get("tools") or [])
    )


def conversation_rows(audit: Path) -> list[dict[str, Any]]:
    """One row per context segment and per summarization request of an accepted run."""
    rows: list[dict[str, Any]] = []
    segment = 0
    first: dict[str, Any] | None = None
    last: Exchange | None = None
    for item in exchanges(audit):
        if item.kind == AGENT_KIND:
            first = first if first is not None else item.request
            last = item
            continue
        if first is not None and last is not None:
            rows.append(_agent_row(segment, first, last))
        rows.append(_row("summary", segment, len(item.request["messages"]), _with_reply(item), []))
        segment += 1
        first = last = None
    if first is not None and last is not None:
        rows.append(_agent_row(segment, first, last))
    if not any(row["row_kind"] == "agent" for row in rows):
        raise ValueError(f"No answered agent request in {audit}")
    return rows


def trained_text(row: dict[str, Any]) -> str:
    """Content and reasoning of the assistant messages the row trains on."""
    return "\n".join(
        message_text(message.get(key))
        for message in row["messages"][row["loss_from"] :]
        if message.get("role") == "assistant"
        for key in ("reasoning_content", "content")
    )


def row_text(row: dict[str, Any]) -> str:
    """All text of the row's messages: content, reasoning and tool-call arguments."""
    parts: list[str] = []
    for message in row["messages"]:
        parts += [
            message_text(message.get("content")),
            message_text(message.get("reasoning_content")),
        ]
        parts += [str(call["function"]["arguments"]) for call in message.get("tool_calls") or []]
    return "\n".join(parts)


def package_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def export_row(**fields: Any) -> dict[str, Any]:
    missing = [name for name in EXPORT_FIELDS if name not in fields]
    extra = sorted(set(fields) - set(EXPORT_FIELDS))
    if missing or extra:
        raise ValueError(f"Export fields differ: missing={missing} extra={extra}")
    return {name: fields[name] for name in EXPORT_FIELDS}
