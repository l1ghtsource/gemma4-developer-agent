import hashlib
from pathlib import Path
from typing import Any

from gemma4_agent.traces.trajectory import COMPACTION_KIND, read_jsonl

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


def final_conversation(audit: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The last agent request's messages plus the final reply, and its tool schemas."""
    requests = read_jsonl(audit / "http_requests.jsonl")
    responses = {
        item["request_number"]: item for item in read_jsonl(audit / "http_responses.jsonl")
    }
    number = max(
        index
        for index, record in enumerate(requests, start=1)
        if record.get("request_kind") != COMPACTION_KIND and index in responses
    )
    request = requests[number - 1]["request"]
    reply = responses[number]["choices"][0]["message"]
    return [*request["messages"], reply], list(request.get("tools") or [])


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
