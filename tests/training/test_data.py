import json
from typing import Any

import pytest

from gemma4_agent.training.data import (
    IGNORE,
    THOUGHT_CLOSE,
    THOUGHT_OPEN,
    RowMismatch,
    build_examples,
    token_labels,
    trained_spans,
    vllm_messages,
)


def render(messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool) -> str:
    """Reproduces the real template's shape: one model turn per episode, thoughts of
    tool-calling turns kept, tool calls ending with <|tool_response>, tool results inside
    the model turn, and a generation prompt only after a non-tool message."""
    parts: list[str] = []
    for index, message in enumerate(messages):
        role = message["role"]
        if role in ("system", "user"):
            parts.append(f"<|turn>{role}\n{message['content']}<turn|>\n")
        elif role == "assistant":
            if index == 0 or messages[index - 1]["role"] != "tool":
                parts.append("<|turn>model\n")
            calls = message.get("tool_calls")
            if message.get("reasoning_content") and calls:
                parts.append(f"<|channel>thought\n{message['reasoning_content']}\n<channel|>")
            for item in calls or []:
                function = item["function"]
                arguments = json.dumps(function["arguments"], sort_keys=True)
                parts.append(f"<|tool_call>call:{function['name']}{arguments}<tool_call|>")
            parts.append("<|tool_response>" if calls else f"{message['content']}<turn|>\n")
        elif role == "tool":
            parts.append(f"tool:{message['content']}<tool_response|>")
    if generation and messages[-1]["role"] != "tool":
        parts.append("<|turn>model\n")
    return "".join(parts)


def characters(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    return [ord(c) for c in text], [(i, i + 1) for i in range(len(text))]


def call(identifier: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


EPISODE: list[dict[str, Any]] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
    {
        "role": "assistant",
        "reasoning_content": "t1",
        "tool_calls": [call("a", "read", '{"p": "x"}')],
    },
    {"role": "tool", "tool_call_id": "a", "content": "X"},
    {"role": "assistant", "reasoning_content": "t2", "tool_calls": [call("b", "edit", "")]},
    {"role": "tool", "tool_call_id": "b", "content": "ok"},
    {"role": "assistant", "content": "Done.", "reasoning_content": "t3"},
]


def test_vllm_messages_parse_arguments_like_vllm() -> None:
    prepared = vllm_messages([*EPISODE, {"role": "assistant", "content": "x", "tool_calls": []}])
    assert prepared[2]["tool_calls"][0]["function"]["arguments"] == {"p": "x"}
    assert prepared[4]["tool_calls"][0]["function"]["arguments"] == {}
    assert "tool_calls" not in prepared[-1]
    assert EPISODE[2]["tool_calls"][0]["function"]["arguments"] == '{"p": "x"}'


def test_spans_are_exactly_what_the_model_generated() -> None:
    text, spans = trained_spans(EPISODE, [], 2, render)
    assert [text[a:b] for a, b in spans] == [
        '<|channel>thought\nt1\n<channel|><|tool_call>call:read{"p": "x"}<tool_call|><|tool_response>',
        "<|channel>thought\nt2\n<channel|><|tool_call>call:edit{}<tool_call|><|tool_response>",
        "<|channel>thought\nt3<channel|>Done.<turn|>\n",
    ]
    assert "tool:X" not in "".join(text[a:b] for a, b in spans)


def test_messages_before_loss_from_are_context() -> None:
    _, spans = trained_spans(EPISODE, [], 4, render)
    assert len(spans) == 2


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning"])
def test_a_final_text_reply_is_trained_with_the_thought_the_model_generated(key: str) -> None:
    reply = {"role": "assistant", "content": "Done.", key: "r9"}
    messages = [*EPISODE[:-1], reply]
    plain, _ = trained_spans(EPISODE[:-1], [], 2, render)
    text, spans = trained_spans(messages, [], 2, render)
    thought = f"{THOUGHT_OPEN}r9{THOUGHT_CLOSE}"
    assert thought == "<|channel>thought\nr9<channel|>"
    start, end = spans[-1]
    assert text[start:end] == thought + "Done.<turn|>\n"
    assert text.endswith(text[start:end])
    assert text == plain + thought + "Done.<turn|>\n"
    assert spans[:-1] == trained_spans(EPISODE[:-1], [], 2, render)[1]
    assert spans[:-1] == trained_spans(EPISODE, [], 2, render)[1][:-1]


def test_the_stored_reasoning_is_inserted_exactly() -> None:
    reasoning = "\n  r9 \n"
    reply = {"role": "assistant", "content": "Done.", "reasoning_content": reasoning}
    text, spans = trained_spans([*EPISODE[:-1], reply], [], 2, render)
    start, end = spans[-1]
    assert text[start:end] == f"<|channel>thought\n{reasoning}<channel|>Done.<turn|>\n"


@pytest.mark.parametrize(
    "silent",
    [
        {"role": "assistant", "content": "Done."},
        {"role": "assistant", "content": "Done.", "reasoning_content": ""},
        {"role": "assistant", "content": "Done.", "reasoning": " \n"},
        {"role": "assistant", "content": "Done.", "reasoning_content": None, "reasoning": None},
    ],
)
def test_a_final_text_reply_without_reasoning_is_not_trained(silent: dict[str, Any]) -> None:
    messages = [*EPISODE[:-1], silent]
    text, spans = trained_spans(messages, [], 2, render)
    assert text == render(vllm_messages(messages), [], False)
    assert len(spans) == 2
    assert spans[-1][1] == text.index("tool:ok")


def test_a_tool_call_without_reasoning_is_not_trained() -> None:
    quiet = [*EPISODE[:4], {"role": "assistant", "tool_calls": [call("b", "edit", "")]}]
    messages = [*quiet, EPISODE[5], EPISODE[6]]
    text, spans = trained_spans(messages, [], 2, render)
    assert [text[a:b] for a, b in spans] == [
        '<|channel>thought\nt1\n<channel|><|tool_call>call:read{"p": "x"}<tool_call|><|tool_response>',
        "<|channel>thought\nt3<channel|>Done.<turn|>\n",
    ]


def test_a_text_reply_followed_by_more_messages_is_not_trained() -> None:
    messages = [
        EPISODE[0],
        EPISODE[1],
        {"role": "assistant", "content": "Summary.", "reasoning_content": "r1"},
        {"role": "user", "content": "go on"},
    ]
    text, spans = trained_spans(messages, [], 2, render)
    assert spans == ()
    assert text == render(messages, [], False)


def test_a_later_final_reply_leaves_an_earlier_text_reply_as_context() -> None:
    messages = [
        EPISODE[0],
        EPISODE[1],
        {"role": "assistant", "content": "Summary.", "reasoning_content": "r1"},
        {"role": "user", "content": "go on"},
        {"role": "assistant", "content": "More.", "reasoning_content": "r2"},
    ]
    text, spans = trained_spans(messages, [], 2, render)
    [(start, end)] = spans
    assert text[start:end] == "<|channel>thought\nr2<channel|>More.<turn|>\n"
    assert "r1" not in text


def test_a_template_that_rewrites_history_is_refused() -> None:
    def unstable(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool
    ) -> str:
        return render(messages, tools, generation) + f"[{len(messages)}]"

    with pytest.raises(RowMismatch):
        trained_spans(EPISODE, [], 2, unstable)


def test_labels_keep_only_tokens_inside_spans() -> None:
    ids, offsets = characters("abcdef")
    assert token_labels(ids, offsets, ((1, 3),)) == [
        IGNORE,
        ord("b"),
        ord("c"),
        IGNORE,
        IGNORE,
        IGNORE,
    ]


def test_build_examples_counts_what_it_skips() -> None:
    good = {
        "task_id": "t",
        "row_kind": "agent",
        "segment": 0,
        "loss_from": 2,
        "messages": EPISODE,
        "tools": [],
    }
    long = good | {
        "task_id": "long",
        "messages": [
            *EPISODE[:2],
            {"role": "assistant", "content": "y" * 500, "reasoning_content": "r"},
        ],
    }
    examples, skipped = build_examples([good, long], render, characters, max_tokens=400)
    assert [example.key for example in examples] == ["t:agent:0"]
    assert skipped == {"too_long": 1}
    assert sum(label != IGNORE for label in examples[0].labels) > 0


def test_build_examples_skips_a_row_whose_only_reply_has_no_reasoning() -> None:
    row = {
        "task_id": "quiet",
        "row_kind": "agent",
        "segment": 0,
        "loss_from": 2,
        "messages": [*EPISODE[:2], {"role": "assistant", "content": "Done."}],
        "tools": [],
    }
    examples, skipped = build_examples([row], render, characters)
    assert examples == []
    assert skipped == {"no_trained_tokens": 1}


def test_build_examples_counts_rows_whose_rendering_is_not_prefix_stable() -> None:
    def unstable_for_bad_tasks(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], generation: bool
    ) -> str:
        text = render(messages, tools, generation)
        return text + f"[{len(messages)}]" if messages[1]["content"] == "bad" else text

    good = {
        "task_id": "t",
        "row_kind": "agent",
        "segment": 0,
        "loss_from": 2,
        "messages": EPISODE,
        "tools": [],
    }
    bad = good | {
        "task_id": "bad",
        "messages": [EPISODE[0], {"role": "user", "content": "bad"}, *EPISODE[2:]],
    }
    examples, skipped = build_examples([bad, good], unstable_for_bad_tasks, characters)
    assert [example.key for example in examples] == ["t:agent:0"]
    assert skipped == {"prefix_mismatch": 1}
