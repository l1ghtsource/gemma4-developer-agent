from copy import deepcopy
from typing import Any

import jinja2
import pytest

from gemma4_agent.trajectories.budgets import apply_gemma_template, training_encoding
from gemma4_agent.trajectories.quality import observation_mask_errors, reasoning_mask_errors

GUARD = "if thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')"
TEMPLATE = (
    "{% set ns_turn = namespace(last_user_idx=-1) %}"
    "{% for message in messages %}"
    "{{ '<turn>' + message.role + '\\n' }}"
    "{% set thinking_text = message.get('reasoning') or message.get('reasoning_content') %}"
    "{% " + GUARD + " %}{{ '<thought>' + thinking_text + '</thought>' }}{% endif %}"
    "{{ message.get('content') or '' }}"
    "{% if message.get('tool_calls') %}<call>{% endif %}"
    "<end>{% endfor %}"
    "{% if add_generation_prompt %}{{ '<turn>assistant\\n' }}{% endif %}"
)


class TemplateTokenizer:
    chat_template = TEMPLATE

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool = False,
        chat_template: str | None = None,
        **kwargs: Any,
    ) -> Any:
        text = jinja2.Template(chat_template or self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt
        )
        return [ord(char) for char in text] if tokenize else text

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


@pytest.fixture
def messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Original policy."},
        {"role": "user", "content": "Original issue."},
        {
            "role": "assistant",
            "reasoning_content": "I will check the source.",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}],
        },
        {"role": "tool", "tool_call_id": "read", "content": "ORIGINAL_OBSERVATION"},
        {
            "role": "assistant",
            "reasoning_content": "The shown check supports this bounded conclusion.\r\nNext λ.",
            "content": "The requested change is complete.",
        },
    ]


def test_real_template_branch_uses_final_reasoning_without_changing_originals(
    messages: list[dict[str, Any]],
) -> None:
    tokenizer = TemplateTokenizer()
    original = deepcopy(messages)
    ordinary = tokenizer.apply_chat_template(messages, tokenize=False)
    adapted = apply_gemma_template(tokenizer, messages, tokenize=False)
    assert messages[-1]["reasoning_content"] not in ordinary
    assert "<thought>" + messages[-1]["reasoning_content"] + "</thought>" in adapted
    assert messages[-1]["content"] in adapted
    assert messages == original
    assert tokenizer.chat_template == TEMPLATE
    assert apply_gemma_template(tokenizer, messages[:-1], tokenize=False) == (
        tokenizer.apply_chat_template(messages[:-1], tokenize=False)
    )


def test_final_reasoning_and_final_answer_have_loss_but_observations_do_not(
    messages: list[dict[str, Any]],
) -> None:
    tokenizer = TemplateTokenizer()
    encoding = training_encoding(tokenizer, messages, [])
    record = {"messages": messages, "tools": [], "encoding": encoding}
    assert reasoning_mask_errors(record, tokenizer, require_each_action=False) == []
    assert observation_mask_errors(record, tokenizer) == []
    rendered = apply_gemma_template(tokenizer, messages, tokenize=False)
    for body, expected in [
        (messages[-1]["reasoning_content"], 1),
        (messages[-1]["content"], 1),
        (messages[-2]["content"], 0),
    ]:
        start = rendered.index(body)
        assert encoding["loss_mask"][start : start + len(body)] == [expected] * len(body)
    assert encoding["chat_template_adapter"] == "final_reasoning_field_v1"


def test_final_reasoning_mask_corruption_still_refuses(messages: list[dict[str, Any]]) -> None:
    tokenizer = TemplateTokenizer()
    encoding = training_encoding(tokenizer, messages, [])
    rendered = apply_gemma_template(tokenizer, messages, tokenize=False)
    encoding["loss_mask"][rendered.index(messages[-1]["reasoning_content"])] = 0
    record = {"messages": messages, "tools": [], "encoding": encoding}
    assert "reasoning_not_loss_target:4" in reasoning_mask_errors(
        record, tokenizer, require_each_action=False
    )


@pytest.mark.parametrize("template", ["incompatible template", TEMPLATE + GUARD])
def test_unrecognized_or_ambiguous_template_refuses_without_silent_fallback(
    messages: list[dict[str, Any]], template: str
) -> None:
    tokenizer = TemplateTokenizer()
    tokenizer.chat_template = template
    with pytest.raises(ValueError, match="pinned thought-channel template"):
        apply_gemma_template(tokenizer, messages, tokenize=False)


@pytest.mark.parametrize("reasoning", [None, ""])
def test_no_final_reasoning_does_not_replace_the_template(
    messages: list[dict[str, Any]], reasoning: str | None
) -> None:
    tokenizer = TemplateTokenizer()
    messages[-1]["reasoning_content"] = reasoning
    assert apply_gemma_template(tokenizer, messages, tokenize=False) == (
        tokenizer.apply_chat_template(messages, tokenize=False)
    )


def test_alternate_native_reasoning_field_uses_the_same_channel(
    messages: list[dict[str, Any]],
) -> None:
    messages[-1]["reasoning"] = messages[-1].pop("reasoning_content")
    rendered = apply_gemma_template(TemplateTokenizer(), messages, tokenize=False)
    assert "<thought>" + messages[-1]["reasoning"] + "</thought>" in rendered
