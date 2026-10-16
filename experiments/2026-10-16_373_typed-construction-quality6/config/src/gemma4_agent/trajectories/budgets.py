import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Protocol

from gemma4_agent.trajectories.contracts import StudentLimits


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[dict[str, Any]], **kwargs: Any) -> Any: ...


def gemma_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized = deepcopy(messages)
    for message in serialized:
        for call in message.get("tool_calls", []):
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    return serialized


def apply_gemma_template(tokenizer: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
    """Render original final reasoning through Gemma's existing thought-channel branch."""
    if any(
        message.get("role") == "assistant"
        and not message.get("tool_calls")
        and (message.get("reasoning") or message.get("reasoning_content"))
        for message in messages
    ):
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, str):
            guard = "if thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')"
            if template.count(guard) != 1:
                raise ValueError(
                    "Gemma final reasoning requires the pinned thought-channel template"
                )
            kwargs["chat_template"] = template.replace(
                guard, "if thinking_text and loop.index0 > ns_turn.last_user_idx"
            )
    return tokenizer.apply_chat_template(messages, **kwargs)


def tokens(
    tokenizer: ChatTokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    prompt: bool = False,
) -> int:
    serialized = gemma_messages(messages)
    value = apply_gemma_template(
        tokenizer,
        serialized,
        tools=tools,
        tokenize=True,
        add_generation_prompt=prompt,
        enable_thinking=True,
    )
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("One trajectory must produce one token sequence")
        value = value[0]
    return len(value)


def training_encoding(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    """Mask real observations even though Gemma renders them inside model turns."""
    serialized = gemma_messages(messages)

    def render(prefix: list[dict[str, Any]], *, prompt: bool = False) -> str:
        return apply_gemma_template(
            tokenizer,
            prefix,
            tools=tools,
            tokenize=False,
            add_generation_prompt=prompt,
            enable_thinking=True,
        )

    text = render(serialized)
    spans = []
    for index, message in enumerate(serialized):
        if message["role"] != "assistant":
            continue
        prefix = render(serialized[:index], prompt=True)
        completion = render(serialized[: index + 1])
        if message.get("tool_calls") and completion.endswith("<|tool_response>"):
            completion = completion[: -len("<|tool_response>")]
        if not text.startswith(prefix) or not text.startswith(completion):
            raise ValueError("Gemma template changed earlier observations when appending an action")
        if len(completion) <= len(prefix):
            raise ValueError("Empty Gemma assistant target")
        spans.append((len(prefix), len(completion)))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    identifiers = list(encoded["input_ids"])
    if len(identifiers) != tokens(tokenizer, serialized, tools):
        raise ValueError("Training tokenization differs from the context budget tokenizer")
    mask = [
        int(any(start <= left and right <= end and right > left for start, end in spans))
        for left, right in encoded["offset_mapping"]
    ]
    if not any(mask):
        raise ValueError("No assistant training targets")
    return {
        "input_ids": identifiers,
        "loss_mask": mask,
        "labels": [
            identifier if selected else -100
            for identifier, selected in zip(identifiers, mask, strict=True)
        ],
        "chat_template_kwargs": {"enable_thinking": True},
        "chat_template_adapter": "final_reasoning_field_v1",
        "assistant_target_tokens": sum(mask),
    }


def check_limits(
    tokenizer: ChatTokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    limits: StudentLimits,
    tool_seconds: float,
) -> dict[str, Any]:
    if not messages or messages[0]["role"] != "system":
        raise ValueError("A complete system and task prefix is required")
    observations: dict[str, str] = {}
    calls: list[str] = []
    output_tokens = 0
    max_context = 0
    virtual = tool_seconds
    previous_prompt = 0
    turns = 0
    requests = []
    for index, message in enumerate(messages):
        if message["role"] == "tool":
            identifier = message["tool_call_id"]
            if identifier not in calls or identifier in observations:
                raise ValueError("Tool observation has no unique preceding call")
            observations[identifier] = message["content"]
        if message["role"] != "assistant":
            continue
        turns += 1
        prompt = tokens(tokenizer, messages[:index], tools, prompt=True)
        completion = tokens(tokenizer, messages[: index + 1], tools) - prompt
        if completion <= 0:
            raise ValueError("Tokenizer did not serialize a nonempty assistant completion")
        output_tokens += completion
        max_context = max(max_context, prompt + completion)
        new_prompt = max(0, prompt - previous_prompt) if prompt >= previous_prompt else prompt
        cost = 0.0289 * completion + 0.00069 * new_prompt + 0.000055 * prompt
        previous_prompt = prompt
        virtual += cost
        requests.append(
            {"prompt_tokens": prompt, "completion_tokens": completion, "virtual_l4_s": cost}
        )
        for call in message.get("tool_calls", []):
            identifier = call["id"]
            if identifier in calls:
                raise ValueError("Duplicate tool call identity")
            if isinstance(call["function"]["arguments"], str):
                json.loads(call["function"]["arguments"])
            calls.append(identifier)
    if set(calls) != set(observations):
        raise ValueError("Every tool action requires a real replay observation")
    total = tokens(tokenizer, messages, tools)
    errors = []
    for label, actual, allowed in [
        ("context_tokens", max_context, limits.context_tokens),
        ("sequence_tokens", total, limits.sequence_tokens),
        ("generated_tokens", output_tokens, limits.generated_tokens),
        ("tool_calls", len(calls), limits.tool_calls),
        ("turns", turns, limits.turns),
        ("virtual_l4_s", virtual, limits.virtual_l4_seconds),
    ]:
        if actual > allowed:
            errors.append(f"{label}: {actual} > {allowed}")
    return {
        "passed": not errors,
        "errors": errors,
        "sequence_tokens": total,
        "max_context_tokens": max_context,
        "generated_tokens": output_tokens,
        "tool_calls": len(calls),
        "turns": turns,
        "tool_wall_s": tool_seconds,
        "virtual_l4_s": virtual,
        "per_request": requests,
        "timing_scope": "Gemma serialized target plus real replay tools; excludes teacher/compressor generation and verifier time",
        "real_l4_qualified": False,
    }
