import copy
import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IGNORE = -100
MAX_TOKENS = 32768
TEMPLATE_KWARGS = {"enable_thinking": True}
THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_CLOSE = "<channel|>"

Render = Callable[[list[dict[str, Any]], list[dict[str, Any]], bool], str]
Tokenize = Callable[[str], tuple[list[int], list[tuple[int, int]]]]


class RowMismatch(ValueError):
    """A rendering that is not a prefix of the next one; its spans cannot be trusted."""


@dataclass(frozen=True)
class Example:
    key: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


def vllm_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as vLLM hands them to the chat template: tool-call arguments as objects."""
    prepared = copy.deepcopy(messages)
    for message in prepared:
        if message.get("role") != "assistant" or "tool_calls" not in message:
            continue
        calls = message["tool_calls"]
        if not isinstance(calls, list):
            continue
        if not calls:
            message.pop("tool_calls")
            continue
        for item in calls:
            arguments = item["function"].get("arguments")
            if not arguments:
                item["function"]["arguments"] = {}
            elif not isinstance(arguments, dict | list):
                item["function"]["arguments"] = json.loads(arguments)
    return prepared


def trained_spans(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], loss_from: int, render: Render
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """The text to tokenize and the character spans the model generated from `loss_from` on.

    Only assistant messages that carry reasoning are trained, so the model never learns to
    skip its thought. The template renders the thought of tool-call turns but drops it from a
    text-only reply; the last message of a row, if it is such a reply, gets its stored
    reasoning inserted in the channel markers, so the text is the plain rendering extended
    there. A text-only reply followed by more messages is context, not a span.
    """
    prepared = vllm_messages(messages)
    full = render(prepared, tools, False)
    spans: list[tuple[int, int]] = []
    for index in range(loss_from, len(prepared)):
        message = prepared[index]
        if message.get("role") != "assistant":
            continue
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if not reasoning.strip():
            continue
        before = render(prepared[:index], tools, True)
        after = render(prepared[: index + 1], tools, False)
        if not after.startswith(before) or not full.startswith(after):
            raise RowMismatch(f"Rendering of message {index} is not prefix-stable")
        if after[len(before) :].startswith("<|channel>"):
            spans.append((len(before), len(after)))
        elif index == len(prepared) - 1:
            thought = THOUGHT_OPEN + reasoning + THOUGHT_CLOSE
            full = full[: len(before)] + thought + full[len(before) :]
            spans.append((len(before), len(after) + len(thought)))
    return full, tuple(spans)


def token_labels(
    ids: list[int], offsets: list[tuple[int, int]], spans: tuple[tuple[int, int], ...]
) -> list[int]:
    """Keep a token's id only when the token lies fully inside a generated span."""
    labels = []
    for token, (start, end) in zip(ids, offsets, strict=True):
        inside = end > start and any(low <= start and end <= high for low, high in spans)
        labels.append(token if inside else IGNORE)
    return labels


def build_examples(
    rows: Iterable[dict[str, Any]], render: Render, tokenize: Tokenize, max_tokens: int = MAX_TOKENS
) -> tuple[list[Example], Counter[str]]:
    examples: list[Example] = []
    skipped: Counter[str] = Counter()
    for row in rows:
        key = f"{row['task_id']}:{row['row_kind']}:{row['segment']}"
        try:
            text, spans = trained_spans(row["messages"], row["tools"], row["loss_from"], render)
        except RowMismatch:
            skipped["prefix_mismatch"] += 1
            continue
        ids, offsets = tokenize(text)
        if len(ids) > max_tokens:
            skipped["too_long"] += 1
            continue
        labels = token_labels(ids, offsets, spans)
        if all(label == IGNORE for label in labels):
            skipped["no_trained_tokens"] += 1
            continue
        examples.append(Example(key, tuple(ids), tuple(labels)))
    return examples, skipped


def template_renderer(model_dir: Path) -> Render:
    """Render with the model's own chat template, as vLLM does for scoring."""
    from transformers import AutoTokenizer  # ty: ignore[unresolved-import]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def render(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool
    ) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            add_generation_prompt=generation,
            tokenize=False,
            **TEMPLATE_KWARGS,
        )

    return render


def template_tokenizer(model_dir: Path) -> Tokenize:
    from transformers import AutoTokenizer  # ty: ignore[unresolved-import]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def tokenize(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]

    return tokenize
