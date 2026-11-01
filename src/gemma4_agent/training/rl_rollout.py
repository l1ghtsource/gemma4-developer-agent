import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def capture_request(request: dict[str, Any]) -> dict[str, Any]:
    """Add transport-only logging fields; never render messages or tool calls."""
    if request.get("stream") or request.get("n", 1) != 1:
        raise ValueError("RL capture needs one non-streaming response")
    request = {
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        **request,
    }
    temperature = request.get("temperature", 0)
    if (
        request.get("top_p") != 1.0
        or type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Declare positive temperature and top_p=1 for this RL profile")
    if request.get("top_k", -1) not in (-1, 0) or request.get("min_p", 0) != 0:
        raise ValueError("This RL profile disables top_k/min_p")
    if request.get("presence_penalty", 0) or request.get("frequency_penalty", 0):
        raise ValueError("This RL profile disables repetition penalties")
    if request.get("repetition_penalty", 1) != 1:
        raise ValueError("This RL profile disables repetition penalties")
    return {
        **request,
        "logprobs": True,
        "top_logprobs": 0,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }


def _ids(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("Missing exact token IDs; text reconstruction is forbidden")
    if any(type(x) is not int or x < 0 for x in value):
        raise ValueError("Invalid token ID")
    return tuple(value)


@dataclass(frozen=True)
class RolloutTurn:
    response_id: str
    policy_sha256: str
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    behavior_logprobs: tuple[float, ...]
    temperature: float
    finish_reason: str
    request_sha256: str
    response_sha256: str

    def __post_init__(self) -> None:
        if not self.response_id or not self.prompt_ids or not self.response_ids:
            raise ValueError("Incomplete physical generation")
        if any(type(x) is not int or x < 0 for x in self.prompt_ids + self.response_ids):
            raise ValueError("Invalid token ID")
        if len(self.response_ids) != len(self.behavior_logprobs) or any(
            not math.isfinite(p) or p > 1e-6 for p in self.behavior_logprobs
        ):
            raise ValueError("Invalid sampled log probabilities")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid sampling temperature")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decode_capture(
    request: dict[str, Any], response: dict[str, Any], policy_sha256: str, logprobs_mode: str
) -> RolloutTurn:
    if logprobs_mode != "processed_logprobs":
        raise ValueError("Server must return processed sampling logprobs")
    if len(policy_sha256) != 64 or any(c not in "0123456789abcdef" for c in policy_sha256):
        raise ValueError("Missing checkpoint identity")
    if capture_request(request) != request:
        raise ValueError("Exact capture request flags are missing")
    choices = response.get("choices", [])
    if len(choices) != 1 or not response.get("id"):
        raise ValueError("Missing response identity or ambiguous choices")
    choice = choices[0]
    prompt, output = _ids(response.get("prompt_token_ids")), _ids(choice.get("token_ids"))
    entries = (choice.get("logprobs") or {}).get("content") or []
    usage = response.get("usage") or {}
    if len(entries) != len(output) or usage.get("completion_tokens") != len(output):
        raise ValueError("Incomplete sampled token/logprob coverage")
    if usage.get("prompt_tokens") != len(prompt):
        raise ValueError("Prompt IDs disagree with actual usage")
    logprobs = []
    for token, entry in zip(output, entries, strict=True):
        if entry.get("token") != f"token_id:{token}":
            raise ValueError("Logprob identity differs from sampled token ID")
        value = entry.get("logprob")
        if type(value) not in (int, float) or not math.isfinite(value) or value > 1e-6:
            raise ValueError("Invalid sampled log probability")
        logprobs.append(float(value))
    finish = choice.get("finish_reason")
    if finish not in ("stop", "tool_calls", "length"):
        raise ValueError("Unknown or failed generation must not enter policy loss")
    return RolloutTurn(
        response["id"],
        policy_sha256,
        prompt,
        output,
        tuple(logprobs),
        float(request["temperature"]),
        finish,
        sha256_json(request),
        sha256_json(response),
    )


@dataclass(frozen=True)
class Episode:
    task_id: str
    attempt_id: str
    policy_sha256: str
    resolved: bool | None
    infrastructure_error: bool
    turns: tuple[RolloutTurn, ...]


def exact_examples(episode: Episode, advantage: float, max_context: int) -> list[dict[str, Any]]:
    """One actual conditional generation per row; all observations remain context."""
    if episode.infrastructure_error or type(episode.resolved) is not bool:
        raise ValueError("Unevaluated episode cannot receive policy loss")
    if not episode.turns or not math.isfinite(advantage):
        raise ValueError("Missing actor turns or invalid advantage")
    rows = []
    seen = set()
    for turn in episode.turns:
        if turn.policy_sha256 != episode.policy_sha256 or turn.response_id in seen:
            raise ValueError("Mixed policy or duplicate generation")
        seen.add(turn.response_id)
        ids = list(turn.prompt_ids + turn.response_ids)
        if len(ids) > max_context:
            raise ValueError("Exact episode exceeds training context; truncation is forbidden")
        rows.append(
            {
                "id": turn.response_id,
                "task_id": episode.task_id,
                "attempt_id": episode.attempt_id,
                "policy_sha256": turn.policy_sha256,
                "input_ids": ids,
                "labels": [-100] * len(turn.prompt_ids) + list(turn.response_ids),
                "response_positions": list(range(len(turn.prompt_ids), len(ids))),
                "behavior_logprobs": list(turn.behavior_logprobs),
                "temperature": turn.temperature,
                "advantage": advantage,
                "finish_reason": turn.finish_reason,
                "request_sha256": turn.request_sha256,
                "response_sha256": turn.response_sha256,
            }
        )
    return rows
