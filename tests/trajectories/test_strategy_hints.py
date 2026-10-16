import asyncio
import gzip
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories import strategy_hints as strategy
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import NaturalSettings, public_generation_request
from gemma4_agent.trajectories.natural_factory import collect_natural_task
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture
from gemma4_agent.trajectories.teaching_hints import (
    build_teaching_hint,
    hint_mode,
    teacher_generation_messages,
)


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    task = {
        "instance_id": "strategy-fixture",
        "repo": "fixture/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Return the requested value.",
        "test_patch": "WITHHELD_TEST_MARKER",
        "hints_text": "UNREGISTERED_HINT_MARKER",
    }
    patch = "--- a/value.py\n+++ b/value.py\n@@ -1 +1 @@\n-value = 123456\n+value = 987654\n"
    instruction = "Inspect value.py and its callers; consider which input determines the return value, then check that behavior with an issue-derived assertion."
    config = CollectionConfig(
        docker_host="unused",
        gemma_tokenizer="unused",
        teacher_tokenizer="fixture-tokenizer",
    )
    state = SimpleNamespace(
        task=task,
        patch=patch,
        policy="Return one bounded investigation instruction.",
        instruction=instruction,
        config=config,
        output=tmp_path / "strategy",
        requests=[],
        token_count=12,
        payload={
            "id": "synthetic-response-1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps({"instruction": instruction}, indent=2),
                        "reasoning_content": "PRIVATE_PLAN",
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        },
    )

    def respond(request: httpx.Request) -> httpx.Response:
        state.requests.append(json.loads(request.content))
        return httpx.Response(200, json=state.payload)

    monkeypatch.setattr(
        ProviderCapture,
        "client",
        lambda self: CapturedClient(self, transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: SimpleNamespace(
                    apply_chat_template=lambda *a, **k: {
                        "input_ids": list(range(state.token_count)),
                        "attention_mask": list(range(state.token_count)),
                    }
                )
            )
        ),
    )
    return state


def generate(fixture: SimpleNamespace) -> Any:
    return asyncio.run(
        strategy.generate_strategy_hint(
            fixture.config,
            fixture.task,
            fixture.patch,
            fixture.output,
            fixture.policy,
        )
    )


def test_separate_costed_instruction_preserves_answer_and_keeps_reference_out_of_solve(
    fixture: SimpleNamespace,
) -> None:
    hint = generate(fixture)
    assert hint.instruction == fixture.instruction
    raw_answer = fixture.payload["choices"][0]["message"]["content"]
    assert hint.generator_answer_sha256 == hashlib.sha256(raw_answer.encode()).hexdigest()
    assert hint.instruction_sha256 == hashlib.sha256(fixture.instruction.encode()).hexdigest()
    assert (fixture.output / "answer.txt").read_text() == raw_answer
    assert (fixture.output / "instruction.txt").read_text() == fixture.instruction
    assert hint.schema_version == "reference_strategy_hint_v2"
    assert hint_mode(hint) == "reference_strategy"
    assert len(fixture.requests) == 1
    request = fixture.requests[0]
    assert request["max_tokens"] == 2048
    assert request["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert (
        request["response_format"]["json_schema"]["schema"] == strategy.strategy_response_schema()
    )
    assert fixture.patch in json.loads(request["messages"][1]["content"]).values()
    assert all(
        text not in json.dumps(request)
        for text in ["WITHHELD_TEST_MARKER", "UNREGISTERED_HINT_MARKER"]
    )
    student = [
        {"role": "system", "content": "public policy"},
        {"role": "user", "content": fixture.task["problem_statement"]},
    ]
    original = deepcopy(student)
    actual = public_generation_request(
        fixture.config,
        NaturalSettings(teaching_mode="reference_strategy"),
        student,
        [],
        final=True,
        teaching_hint=hint,
    )["messages"]
    assert actual == teacher_generation_messages(student, hint)
    assert fixture.instruction in actual[0]["content"]
    assert all(value not in json.dumps(actual) for value in ["987654", "123456", "PRIVATE_PLAN"])
    assert student == original
    assert actual[1:] == student[1:]
    assert json.loads((fixture.output / "usage.json").read_bytes())["usage_complete"]
    assert json.loads((fixture.output / "audit.json").read_bytes())["training_qualified"] is False


@pytest.mark.parametrize(
    "mutation",
    ["task", "issue", "patch", "policy", "answer", "hint", "request", "provider", "decoded"],
)
def test_instruction_audit_refuses_changed_source_context_or_original_text(
    fixture: SimpleNamespace, mutation: str
) -> None:
    generate(fixture)
    if mutation == "task":
        fixture.task["instance_id"] = "other-task"
    elif mutation == "issue":
        fixture.task["problem_statement"] += " Extra obligation."
    elif mutation == "patch":
        fixture.patch = fixture.patch.replace("987654", "987655")
    elif mutation == "policy":
        fixture.policy += " Extra private information."
    elif mutation == "answer":
        (fixture.output / "answer.txt").write_text("Rewritten instruction.")
    elif mutation == "decoded":
        (fixture.output / "instruction.txt").write_text("Rewritten instruction.")
    elif mutation == "hint":
        path = fixture.output / "hint.json"
        value = json.loads(path.read_bytes())
        value["instruction"] = "Rewritten instruction."
        path.write_text(json.dumps(value))
    elif mutation == "request":
        path = fixture.output / "effective_request.json"
        value = json.loads(path.read_bytes())
        value["messages"].append({"role": "user", "content": "FUTURE_OBSERVATION"})
        path.write_text(json.dumps(value))
    elif mutation == "provider":
        path = fixture.output / "provider.jsonl.gz"
        with gzip.open(path, "rt") as stream:
            value = json.loads(stream.readline())
        value["response"]["choices"][0]["message"]["content"] = "Rewritten response."
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps(value) + "\n")
    with pytest.raises(ValueError, match=r"changed|differs|binding"):
        strategy.audit_strategy_hint(
            fixture.config, fixture.task, fixture.patch, fixture.output, fixture.policy
        )


@pytest.mark.parametrize("failure", ["missing_usage", "length", "two_choices", "not_paragraph"])
def test_failed_instruction_is_costed_preserved_and_never_retried(
    fixture: SimpleNamespace, failure: str
) -> None:
    if failure == "missing_usage":
        fixture.payload.pop("usage")
    elif failure == "length":
        fixture.payload["choices"][0]["finish_reason"] = "length"
    elif failure == "two_choices":
        fixture.payload["choices"].append(deepcopy(fixture.payload["choices"][0]))
    else:
        fixture.payload["choices"][0]["message"]["content"] = json.dumps(
            {"instruction": "First.\nSecond."}
        )
    with pytest.raises(ValueError, match=r"incomplete|completed|bounded ASCII word paragraph"):
        generate(fixture)
    assert len(fixture.requests) == 1
    assert (fixture.output / "usage.json").exists()
    assert (fixture.output / "provider.jsonl.gz").exists()
    assert not (fixture.output / "audit.json").exists()
    with pytest.raises(FileExistsError):
        generate(fixture)
    assert len(fixture.requests) == 1


def test_context_guard_counts_input_ids_not_batch_encoding_fields(
    fixture: SimpleNamespace,
) -> None:
    fixture.token_count = fixture.config.teacher_context_tokens
    with pytest.raises(ValueError, match="exceeds context"):
        generate(fixture)
    assert not fixture.requests


def test_instruction_shape_does_not_certify_truth_or_private_independence(
    fixture: SimpleNamespace,
) -> None:
    answer = "The reference proves an invented library always passes every test."
    hint = strategy.strategy_hint_from_answer(
        fixture.task,
        fixture.patch,
        strategy.strategy_request(fixture.config, fixture.task, fixture.patch, fixture.policy),
        json.dumps({"instruction": answer}),
    )
    assert hint.instruction == answer  # The ordinary downstream semantic reviews remain required.


def test_strategy_cannot_silently_enter_full_training_factory(fixture: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="recorded generator"):
        build_teaching_hint(fixture.task, fixture.patch, "reference_strategy")
    with pytest.raises(ValueError, match="permanently quarantined"):
        asyncio.run(
            collect_natural_task(
                fixture.output,
                fixture.task,
                NaturalSettings(teaching_mode="reference_strategy"),
                fixture.output,
                fixture.output,
            )
        )


@pytest.mark.parametrize(
    "answer",
    [
        "Check the implementation.",
        "{}",
        "[]",
        '{"instruction": 1}',
        '{"instruction": true}',
        '{"instruction": NaN}',
        '{"instruction": "Check value", "extra": "unregistered"}',
        '{"instruction": "Check value", "instr\\u0075ction": "Changed value"}',
        json.dumps({"instruction": " "}),
        json.dumps({"instruction": " Leading space"}),
        json.dumps({"instruction": "Trailing space "}),
        json.dumps({"instruction": "Check  double spaces"}),
        json.dumps({"instruction": "Check\tvalue"}),
        json.dumps({"instruction": "Check\nvalue"}),
        json.dumps({"instruction": "Check value — perhaps"}),
        json.dumps({"instruction": 'Check "value"'}),
        json.dumps({"instruction": "Check `value`"}),
        json.dumps({"instruction": "Check \\value"}),
        json.dumps({"instruction": " ".join(["Check"] * 121)}),
        json.dumps({"instruction": "A" * 1401}),
        " " * 16385,
    ],
)
def test_json_instruction_refuses_ambiguous_or_unbounded_format(
    fixture: SimpleNamespace, answer: str
) -> None:
    with pytest.raises(ValueError, match=r"Strategy"):
        strategy.strategy_hint_from_answer(
            fixture.task,
            fixture.patch,
            strategy.strategy_request(fixture.config, fixture.task, fixture.patch, fixture.policy),
            answer,
        )


def test_instruction_preserves_exact_decoded_field_and_separate_raw_response_digest(
    fixture: SimpleNamespace,
) -> None:
    request = strategy.strategy_request(fixture.config, fixture.task, fixture.patch, fixture.policy)
    plain = '{"instruction": "Check value"}'
    escaped = '{"instruction": "Check\\u0020value"}'
    first = strategy.strategy_hint_from_answer(fixture.task, fixture.patch, request, plain)
    second = strategy.strategy_hint_from_answer(fixture.task, fixture.patch, request, escaped)
    assert first.instruction == second.instruction == "Check value"
    assert first.instruction_sha256 == second.instruction_sha256
    assert first.generator_answer_sha256 != second.generator_answer_sha256


def test_word_bound_is_in_pattern_and_does_not_claim_a_combined_length_constraint(
    fixture: SimpleNamespace,
) -> None:
    schema = strategy.strategy_response_schema()["properties"]["instruction"]
    assert "maxLength" not in schema
    assert schema["pattern"] == strategy.STRATEGY_INSTRUCTION_PATTERN
    text = " ".join(["Check"] * 120)
    hint = strategy.strategy_hint_from_answer(
        fixture.task,
        fixture.patch,
        strategy.strategy_request(fixture.config, fixture.task, fixture.patch, fixture.policy),
        json.dumps({"instruction": text}),
    )
    assert hint.instruction == text
