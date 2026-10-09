import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

CONTEXT_POLICY: dict[str, Any] = {
    "name": "context-v1",
    "context_tokens": 32768,
    "output_tokens": 8192,
    "thinking_tokens": 4096,
    "prompt_margin_tokens": 128,
    "observation_chars": 6000,
    "older_observation_chars": 1200,
    "preserved_initial_messages": 2,
    "history_policy": "Shorten observations, then remove oldest complete action/observation groups; preserve the issue and latest group",
    "sampling_policy": "Retain upstream temperature/top_p; explicitly reserve output and thinking tokens",
}

HISTORY_NOTICE = (
    "Earlier shell observations or complete action/observation groups were shortened to fit "
    "the context window. Repository edits and helper files persist. Re-read relevant files "
    "or use git diff when you need the current state. The original issue remains above."
)


def shorten_observation(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[Earlier shell output omitted; re-run a targeted command for details.]\n"
    available = max(0, limit - len(marker))
    head = (available + 1) // 2
    tail = available // 2
    return text[:head] + marker + (text[-tail:] if tail else "")


def action_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Keep an assistant action and all its tool observations in the same group."""
    groups: list[list[dict[str, Any]]] = []
    for message in messages:
        if not groups or message.get("role") == "assistant":
            groups.append([])
        groups[-1].append(message)
    return groups


def observation(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return message.get("role") == "tool" or (
        message.get("role") == "user"
        and isinstance(content, str)
        and content.startswith("<returncode>")
    )


def fit_history(
    messages: list[dict[str, Any]],
    count_tokens: Callable[[list[dict[str, Any]]], int],
    policy: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create a bounded API view without mutating the full native trajectory."""
    budget = policy["context_tokens"] - policy["output_tokens"] - policy["prompt_margin_tokens"]
    initial = policy["preserved_initial_messages"]
    view = [dict(message) for message in messages]
    shortened = 0
    for message in view[initial:]:
        if observation(message) and isinstance(message.get("content"), str):
            content = shorten_observation(message["content"], policy["observation_chars"])
            shortened += content != message["content"]
            message["content"] = content
    groups = action_groups(view[initial:])
    removed = 0

    def current_view() -> list[dict[str, Any]]:
        notice = [{"role": "user", "content": HISTORY_NOTICE}] if shortened or removed else []
        return view[:initial] + notice + [message for group in groups for message in group]

    bounded = current_view()
    count = count_tokens(bounded)
    if count > budget:
        for group in groups[:-2]:
            for message in group:
                if observation(message) and isinstance(message.get("content"), str):
                    content = shorten_observation(
                        message["content"], policy["older_observation_chars"]
                    )
                    shortened += content != message["content"]
                    message["content"] = content
        bounded = current_view()
        count = count_tokens(bounded)
    while count > budget and len(groups) > 1:
        groups.pop(0)
        removed += 1
        bounded = current_view()
        count = count_tokens(bounded)
    if count > budget:
        raise ValueError(
            f"Original issue and latest complete action group need {count} prompt tokens; "
            f"policy budget is {budget}. Refusing to truncate the issue or orphan tool calls."
        )
    return bounded, {
        "prompt_tokens": count,
        "prompt_budget_tokens": budget,
        "shortened_observations": shortened,
        "removed_action_groups": removed,
        "original_messages": len(messages),
        "api_messages": len(bounded),
    }


def install_context_policy(
    model: Any,
    request: dict[str, Any],
    output: Path,
    *,
    prepare_messages: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Wrap native model queries; retain the original parser, prompts and execution loop."""
    policy = request.get("context_policy")
    if policy is None:
        return {}
    if policy != CONTEXT_POLICY:
        raise ValueError("Unknown frozen context policy")
    base = request["api_base"].removesuffix("/v1").rstrip("/")
    model_id = request["model_name"].removeprefix("openai/")
    client = httpx.Client(timeout=60, trust_env=False)
    original_query = model.query
    stats = {"queries": 0, "compacted_queries": 0, "max_prompt_tokens": 0}
    model.config.model_kwargs.update(
        max_tokens=policy["output_tokens"],
        extra_body={
            "thinking_token_budget": policy["thinking_tokens"],
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )

    def count_tokens(messages: list[dict[str, Any]]) -> int:
        payload = {
            "model": model_id,
            "messages": prepare_messages(messages),
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        if tools is not None:
            payload["tools"] = tools
        response = client.post(base + "/tokenize", json=payload)
        response.raise_for_status()
        return int(response.json()["count"])

    def query(messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        bounded, event = fit_history(messages, count_tokens, policy)
        stats["queries"] += 1
        stats["compacted_queries"] += bool(
            event["shortened_observations"] or event["removed_action_groups"]
        )
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], event["prompt_tokens"])
        with (output / "context_events.jsonl").open("a") as stream:
            stream.write(json.dumps({"query": stats["queries"], **event}) + "\n")
        return original_query(bounded, **kwargs)

    model.query = query
    return stats
