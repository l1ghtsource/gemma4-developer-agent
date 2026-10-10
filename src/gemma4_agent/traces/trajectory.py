import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REASONING_KEYS = ("reasoning_content", "reasoning")
COMPACTION_KIND = "official_compaction"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Step:
    reasoning: str
    content: str
    tool_calls: tuple[ToolCall, ...]
    observations: tuple[str, ...]


@dataclass(frozen=True)
class Trajectory:
    task_id: str
    sample_id: str
    steps: tuple[Step, ...]
    final_text: str
    reasoning_key: str = "reasoning_content"
    usages: tuple[tuple[int, int], ...] = ()
    compacted: bool = False

    @property
    def tool_names(self) -> list[str]:
        return [call.name for step in self.steps for call in step.tool_calls]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"_raw": raw}
    return value if isinstance(value, dict) else {"_raw": raw}


def agent_exchanges(directory: Path) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], bool]:
    """Pair agent requests with their responses and report whether compaction ran."""
    requests = read_jsonl(directory / "http_requests.jsonl")
    responses = {
        item["request_number"]: item for item in read_jsonl(directory / "http_responses.jsonl")
    }
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    compacted = False
    for number, record in enumerate(requests, start=1):
        if record.get("request_kind") == COMPACTION_KIND:
            compacted = True
            continue
        response = responses.get(number)
        if response is not None and response.get("choices"):
            pairs.append((record["request"], response))
    return pairs, compacted


def load_trajectory(directory: Path, task_id: str, sample_id: str) -> Trajectory:
    """Rebuild agent actions and their tool results from one run's HTTP audit."""
    pairs, compacted = agent_exchanges(directory)
    steps: list[Step] = []
    usages: list[tuple[int, int]] = []
    final_text = ""
    reasoning_key = "reasoning_content"
    for index, (_, response) in enumerate(pairs):
        message = response["choices"][0]["message"]
        usage = response.get("usage") or {}
        usages.append(
            (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
        )
        reasoning = ""
        for key in REASONING_KEYS:
            if message.get(key):
                reasoning_key, reasoning = key, message_text(message[key])
                break
        content = message_text(message.get("content"))
        calls = tuple(
            ToolCall(
                str(item.get("id", "")),
                item["function"]["name"],
                parse_arguments(item["function"].get("arguments")),
            )
            for item in message.get("tool_calls") or []
        )
        if not calls and index == len(pairs) - 1:
            final_text = content
            continue
        following = pairs[index + 1][0].get("messages", []) if index + 1 < len(pairs) else []
        results = {
            item.get("tool_call_id"): message_text(item.get("content"))
            for item in following
            if item.get("role") == "tool"
        }
        steps.append(Step(reasoning, content, calls, tuple(results.get(c.id, "") for c in calls)))
    return Trajectory(
        task_id, sample_id, tuple(steps), final_text, reasoning_key, tuple(usages), compacted
    )
