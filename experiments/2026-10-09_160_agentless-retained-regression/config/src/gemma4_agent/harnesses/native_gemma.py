import copy
from typing import Any


class GemmaReasoningBridge:
    """Map Gemma's separate reasoning into SWE thoughts and restore the provider API form."""

    def __init__(self) -> None:
        self.responses: dict[tuple[str, ...], dict[str, Any]] = {}
        self.stats = {"reasoning_responses": 0, "reasoning_history_messages": 0}

    def observe(self, response: Any) -> None:
        for choice in response.choices:
            message = choice.message
            reasoning = getattr(message, "reasoning_content", None)
            if not reasoning:
                continue
            self.stats["reasoning_responses"] += 1
            final = message.content
            calls = getattr(message, "tool_calls", None) or []
            if calls:
                self.responses[tuple(call.id for call in calls)] = {
                    "content": final,
                    "reasoning": reasoning,
                }
            message.content = reasoning + ("\n\n" + final if final else "")

    def prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        view = copy.deepcopy(messages)
        for message in view:
            if message.get("role") != "assistant":
                continue
            calls = tuple(call["id"] for call in message.get("tool_calls") or [])
            if calls in self.responses:
                record = self.responses[calls]
                message["content"] = record["content"]
                message["reasoning"] = record["reasoning"]
            elif message.get("reasoning_content") and not message.get("reasoning"):
                message["reasoning"] = message["reasoning_content"]
        return view

    def forward_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        view = self.prepare_messages(messages)
        self.stats["reasoning_history_messages"] += sum(
            bool(message.get("reasoning")) for message in view
        )
        return view
