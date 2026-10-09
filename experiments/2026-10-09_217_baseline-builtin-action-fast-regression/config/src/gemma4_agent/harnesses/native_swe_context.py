import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.harnesses.native_context import CONTEXT_POLICY, fit_history
from gemma4_agent.harnesses.native_gemma import GemmaReasoningBridge


def text_api_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose SWE-agent's single text blocks to compaction without changing its history."""
    view = copy.deepcopy(messages)
    for message in view:
        content = message.get("content")
        if isinstance(content, list) and len(content) == 1 and content[0].get("type") == "text":
            message["content"] = content[0]["text"]
        message.pop("cache_control", None)
    return view


def install_swe_context_policy(
    model: Any,
    request: dict[str, Any],
    output: Path,
    *,
    prepare_messages: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Bound original SWE-agent API messages, preserving its query retries and tool parser."""
    policy = request.get("context_policy")
    if policy is None:
        return {}
    if policy != CONTEXT_POLICY:
        raise ValueError("Unknown frozen SWE-agent context policy")
    original_query = model._query
    base = request["api_base"].removesuffix("/v1").rstrip("/")
    model_id = request["model_name"].removeprefix("openai/")
    client = httpx.Client(timeout=60, trust_env=False)
    stats = {"queries": 0, "compacted_queries": 0, "max_prompt_tokens": 0}
    model.config.completion_kwargs.update(
        max_tokens=policy["output_tokens"],
        extra_body={
            **model.config.completion_kwargs.get("extra_body", {}),
            "thinking_token_budget": policy["thinking_tokens"],
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )

    def count_tokens(messages: list[dict[str, Any]]) -> int:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": prepare_messages(messages) if prepare_messages is not None else messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        if model.tools.use_function_calling:
            payload["tools"] = model.tools.tools
        response = client.post(base + "/tokenize", json=payload)
        response.raise_for_status()
        return int(response.json()["count"])

    def query(messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        bounded, event = fit_history(text_api_view(messages), count_tokens, policy)
        stats["queries"] += 1
        stats["compacted_queries"] += bool(
            event["shortened_observations"] or event["removed_action_groups"]
        )
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], event["prompt_tokens"])
        with (output / "context_events.jsonl").open("a") as stream:
            stream.write(json.dumps({"query": stats["queries"], **event}) + "\n")
        return original_query(bounded, **kwargs)

    model._query = query
    return stats


def install_completion_audit(
    litellm: Any, output: Path, *, bridge: GemmaReasoningBridge | None = None
) -> dict[str, Any]:
    """Observe provider usage, including reasoning and tool output missed by native estimates."""
    original = litellm.completion
    stats: dict[str, Any] = {
        "requests": 0,
        "responses_with_usage": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "max_context_tokens": 0,
    }

    def complete(*args: Any, **kwargs: Any) -> Any:
        stats["requests"] += 1
        if bridge is not None:
            kwargs["messages"] = bridge.forward_messages(kwargs["messages"])
        response = original(*args, **kwargs)
        usage = getattr(response, "usage", None)
        usage_dict = usage.model_dump() if usage is not None else None
        if usage_dict is not None:
            stats["responses_with_usage"] += 1
            stats["input_tokens"] += usage_dict["prompt_tokens"]
            stats["output_tokens"] += usage_dict["completion_tokens"]
            stats["max_context_tokens"] = max(
                stats["max_context_tokens"], usage_dict["total_tokens"]
            )
        with (output / "model_responses.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {"request": stats["requests"], "response": response.model_dump(mode="json")}
                )
                + "\n"
            )
        if bridge is not None:
            bridge.observe(response)
        return response

    litellm.completion = complete
    return stats
