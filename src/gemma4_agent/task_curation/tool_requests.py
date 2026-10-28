import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.task_curation.contracts import save
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.protocol import completion_budget
from gemma4_agent.task_curation.requests import tokenizer_for
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.provider import ProviderCapture, teacher_client
from gemma4_agent.trajectories.teacher_protocol import teacher_options, teacher_request_tokens


def request_body(
    config: CollectionConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        **teacher_options(config, config.planner_reasoning_effort),
        "messages": messages,
        "tools": tools,
        "tool_choice": "required",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": config.planner_output_tokens,
        "stream": False,
    }


def completed_message(payload: Any, summary: dict[str, Any], cap: int) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TechnicalFailure("invalid_response_shape", "Expected a provider object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise TechnicalFailure("invalid_response_shape", "Expected one provider choice")
    usage = payload.get("usage")
    if not summary["usage_complete"] or not isinstance(usage, dict):
        raise TechnicalFailure("usage_incomplete", "Uncosted provider response")
    if any(
        type(usage.get(k)) is not int or usage[k] < 0
        for k in ("prompt_tokens", "completion_tokens")
    ):
        raise TechnicalFailure("usage_invalid", "Invalid token usage")
    if usage["completion_tokens"] > cap:
        raise TechnicalFailure("completion_cap_exceeded", "Provider exceeded completion cap")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise TechnicalFailure("output_truncated", "Provider output was truncated", usage=usage)
    if choice.get("finish_reason") not in {"stop", "tool_calls"}:
        raise TechnicalFailure("unexpected_finish_reason", "Provider did not finish normally")
    raw = choice.get("message")
    if not isinstance(raw, dict) or raw.get("role") != "assistant":
        raise TechnicalFailure("invalid_response_shape", "Missing assistant message")
    first, second = raw.get("reasoning_content"), raw.get("reasoning")
    if first is not None and second is not None and first != second:
        raise TechnicalFailure("reasoning_conflict", "Native reasoning fields disagree")
    reasoning = first if first is not None else second
    content = raw.get("content")
    if (reasoning is not None and not isinstance(reasoning, str)) or (
        content is not None and not isinstance(content, str)
    ):
        raise TechnicalFailure("invalid_response_shape", "Nontext assistant fields")
    calls = raw.get("tool_calls")
    if not isinstance(calls, list) or not calls or len(calls) > 8:
        raise TechnicalFailure("invalid_tool_calls", "Expected one to eight actual tool calls")
    ids = []
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise TechnicalFailure("invalid_tool_calls", "Invalid function call")
        function = call.get("function")
        if (
            not isinstance(call.get("id"), str)
            or not call["id"]
            or not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not isinstance(function.get("arguments"), str)
        ):
            raise TechnicalFailure("invalid_tool_calls", "Invalid function call fields")
        ids.append(call["id"])
    if len(ids) != len(set(ids)):
        raise TechnicalFailure("duplicate_tool_id", "Duplicate tool call identifier")
    message = {"role": "assistant", "content": content, "tool_calls": calls}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return message


async def call(
    config: CollectionConfig,
    directory: Path,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    count_tokens: Any = None,
) -> dict[str, Any]:
    directory.mkdir(exist_ok=False)
    body = request_body(config, messages, tools)
    count = (
        count_tokens(body)
        if count_tokens
        else teacher_request_tokens(config, tokenizer_for(str(config.teacher_tokenizer)), body)
    )
    context = {
        "prompt_tokens": count,
        "requested_completion": config.planner_output_tokens,
        "context_cap": config.teacher_context_tokens,
        "reserve": 1024,
    }
    try:
        cap = completion_budget(
            count,
            config.planner_output_tokens,
            config.teacher_context_tokens,
            "repository_review_v1",
        )
    except TechnicalFailure:
        save(directory / "context.json", {**context, "http_entered": False})
        raise
    body["max_tokens"] = cap
    save(directory / "request.json", body)
    save(directory / "context.json", {**context, "completion_cap": cap})
    capture = ProviderCapture(directory)
    client = (
        teacher_client(capture, config)
        if transport is None
        else httpx.AsyncClient(
            transport=transport,
            event_hooks={"request": [capture.request], "response": [capture.response]},
        )
    )
    client.timeout = httpx.Timeout(3600)
    try:
        async with asyncio.timeout(3600), client:
            response = await client.post(config.endpoint + "/chat/completions", json=body)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise TechnicalFailure(
            "provider_http_error", "Provider HTTP error", status_code=exc.response.status_code
        ) from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise TechnicalFailure("request_timeout", "Provider request timed out") from exc
    except httpx.TransportError as exc:
        raise TechnicalFailure("transport_error", "Provider transport failed") from exc
    except json.JSONDecodeError as exc:
        raise TechnicalFailure("invalid_provider_json", "Malformed provider response") from exc
    finally:
        save(directory / "usage.json", capture.summary())
    message = completed_message(payload, capture.summary(), cap)
    save(directory / "message.json", message)
    return message
