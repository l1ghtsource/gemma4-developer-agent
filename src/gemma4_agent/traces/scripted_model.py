import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from gemma4_agent.traces.harness import MODEL_ALIAS
from gemma4_agent.traces.trajectory import parse_arguments

Counter = Callable[[dict[str, Any]], Awaitable[int]]


@dataclass
class ScriptedModel:
    """Answer harness requests with prepared assistant messages, in order."""

    messages: list[dict[str, Any]]
    count_prompt: Counter
    count_completion: Counter
    compaction_prefix: str
    served: int = 0
    errors: list[str] = field(default_factory=list)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        history = payload.get("messages", [])
        if any(
            isinstance(item.get("content"), str)
            and item["content"].startswith(self.compaction_prefix)
            for item in history
        ):
            return self._reject("compaction request")
        prior = sum(item.get("role") == "assistant" for item in history)
        if prior != self.served:
            return self._reject(f"expected {self.served} prior assistant messages, got {prior}")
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
