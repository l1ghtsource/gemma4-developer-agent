import hashlib
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import agent_exchanges

EXPORT_FIELDS = (
    "task_id",
    "source_dataset",
    "dataset_revision",
    "image_digest",
    "package_sha256",
    "teacher",
    "sample_id",
    "compression_level",
    "messages",
    "tools",
    "l4_seconds_before",
    "l4_seconds_after",
    "tool_calls",
    "turns",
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


def final_conversation(audit: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The last agent request's messages plus the final reply, and its tool schemas."""
    pairs, _ = agent_exchanges(audit)
    if not pairs:
        raise ValueError(f"No answered agent request in {audit}")
    request, response = pairs[-1]
    messages = [*request["messages"], response["choices"][0]["message"]]
    return [uniform_message(message) for message in messages], list(request.get("tools") or [])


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
