import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.trajectory import message_text, parse_arguments

Counter = Callable[[dict[str, Any]], Awaitable[int]]
Summarizer = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def summary_request(payload: dict[str, Any], prefix: str) -> bool:
    """A harness summarization request: mirrors the observer's compaction predicate.

    The predicate is inline in `gemma4_agent.evaluation.sampling.validate_sampling`.
    """
    messages = payload.get("messages", [])
    return bool(
        prefix
        and not payload.get("tools")
        and len(messages) == 1
        and messages[0].get("role") == "user"
        and isinstance(messages[0].get("content"), str)
        and messages[0]["content"].startswith(prefix)
    )


def same_message(seen: dict[str, Any], sent: dict[str, Any]) -> bool:
    """Match a history message to a served one by tool-call ids, or by text without calls."""
    sent_ids = [call.get("id") for call in sent.get("tool_calls") or []]
    if sent_ids:
        return [call.get("id") for call in seen.get("tool_calls") or []] == sent_ids
    return not seen.get("tool_calls") and message_text(seen.get("content")) == message_text(
        sent.get("content")
    )


@dataclass
class ScriptedModel:
    """Answer harness requests with prepared assistant messages, in order."""

    messages: list[dict[str, Any]]
    count_prompt: Counter
    count_completion: Counter
    compaction_prefix: str
    summarize: Summarizer | None = None
    served: int = 0
    summaries: int = 0
    errors: list[str] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        history = payload.get("messages", [])
        if summary_request(payload, self.compaction_prefix):
            return await self._summary(payload)
        assistant = [item for item in history if item.get("role") == "assistant"]
        if (problem := self._desync(assistant)) is not None:
            return self._reject(problem)
        if self.served >= len(self.messages):
            return self._reject("script exhausted")
        message = self.messages[self.served]
        prompt = await self.count_prompt(payload)
        completion = await self.count_completion(message)
        self.served += 1
        return httpx.Response(
            200,
            json={
                "id": f"scripted-{self.served}",
                "object": "chat.completion",
                "created": 0,
                "model": payload.get("model", ""),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                },
            },
        )

    async def _summary(self, payload: dict[str, Any]) -> httpx.Response:
        """Summaries are not scripted: the live model writes them for the replayed history."""
        if self.summarize is None:
            return self._reject("compaction request")
        try:
            body = await self.summarize(payload)
        except httpx.HTTPStatusError as error:
            return self._reject(f"summary failed: {error!r}: {error.response.text[:300]}")
        except (httpx.HTTPError, ValueError) as error:
            return self._reject(f"summary failed: {error!r}")
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            return self._reject("summary failed: unexpected body")
        self.summaries += 1
        return httpx.Response(200, json=body)

    def _desync(self, assistant: list[dict[str, Any]]) -> str | None:
        """Why the history is out of sync, or None.

        Before compaction every served message is present; after it, the latest ones.
        """
        count = len(assistant)
        if count > self.served:
            return f"history has {count} assistant messages but only {self.served} were served"
        if count < self.served and self.summaries == 0:
            return f"history lost {self.served - count} served messages without a summary"
        first = self.served - count
        for index, seen in enumerate(assistant):
            if not same_message(seen, self.messages[first + index]):
                return f"history message {index} does not match served message {first + index}"
        return None

    def _reject(self, reason: str) -> httpx.Response:
        self.errors.append(reason)
        return httpx.Response(
            400,
            json={
                "error": {"message": "scripted replay: " + reason, "type": "invalid_request_error"}
            },
        )

    @property
    def complete(self) -> bool:
        """The closing text may stay unused when the harness stops right after submit_patch."""
        return not self.errors and self.served >= len(self.messages) - 1

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


def completion_text(message: dict[str, Any]) -> str:
    """What the model generated: reasoning, content and each call as its name and arguments."""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    calls = [
        item["function"]["name"]
        + json.dumps(parse_arguments(item["function"].get("arguments")), ensure_ascii=False)
        for item in message.get("tool_calls") or []
    ]
    return f"{reasoning}\n{message.get('content') or ''}\n" + "\n".join(calls)


def vllm_counters(port: int) -> tuple[Counter, Counter]:
    """Count tokens with the served Gemma tokenizer and chat template."""
    url = f"http://127.0.0.1:{port}/tokenize"

    async def tokenize(body: dict[str, Any]) -> int:
        async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
            response = await client.post(url, json={"model": MODEL_ALIAS, **body})
            response.raise_for_status()
            return int(response.json()["count"])

    async def prompt(payload: dict[str, Any]) -> int:
        return await tokenize(
            {
                "messages": payload["messages"],
                "tools": payload.get("tools"),
                "add_generation_prompt": True,
            }
        )

    async def completion(message: dict[str, Any]) -> int:
        return await tokenize({"prompt": completion_text(message), "add_special_tokens": False})

    return prompt, completion


def vllm_summarizer(port: int, transport: httpx.AsyncBaseTransport | None = None) -> Summarizer:
    """Send a harness summarization request unchanged to the running Gemma server."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    async def summarize(payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(trust_env=False, timeout=1900, transport=transport) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()

    return summarize
