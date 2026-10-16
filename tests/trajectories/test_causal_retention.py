import asyncio
import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from gemma4_agent.trajectories.causal_retention import (
    BoundThoughtVerdict,
    CausalRetentionPlan,
    ThoughtVerdict,
    apply_causal_retention,
    thought_digest,
    thought_fields,
    thought_verdict_schema,
)
from gemma4_agent.trajectories.causal_retention_stage import (
    audit_causal_retention,
    causal_retention_request,
    select_causal_retention,
)
from gemma4_agent.trajectories.contracts import CollectionConfig, json_digest
from gemma4_agent.trajectories.natural import public_prefix
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    task = {
        "instance_id": "new-causal-fixture",
        "repo": "fixture/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Return the requested value.",
        "test_patch": "WITHHELD_TEST_LABEL",
        "hints_text": "PRIVATE_PATCH_PAYLOAD",
    }
    source_policy, selector_policy = "Original public policy.", "Select a whole original field."
    original = [
        *public_prefix(task, source_policy),
        {
            "role": "assistant",
            "reasoning_content": "The reference adds a value.\r\nI will read the actual file.",
            "content": "",
            "tool_calls": [
                {
                    "id": "read",
                    "function": {"name": "read_file", "arguments": "FIRST_PENDING_ACTION"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "read", "content": "ACTUAL_SOURCE: return value"},
        {
            "role": "assistant",
            "reasoning_content": "The observed return uses value.\r\nI will check it.",
            "content": "Keep this original commentary.",
            "tool_calls": [
                {
                    "id": "check",
                    "function": {"name": "run_command", "arguments": "SECOND_PENDING_ACTION"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "check", "content": "ACTUAL_CHECK_PASSED"},
        {
            "role": "assistant",
            "reasoning_content": "FUTURE_FINAL_THOUGHT: the check passed.",
            "content": "Original factual final.",
        },
    ]
    state = SimpleNamespace(
        task=task,
        original=original,
        source_policy=source_policy,
        selector_policy=selector_policy,
        config=CollectionConfig(
            docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
        ),
        output=tmp_path / "selection",
        requests=[],
        tokens=12,
        failure=None,
    )

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        state.requests.append(body)
        index = json.loads(body["messages"][1]["content"])["target_original_thinking"][
            "message_index"
        ]
        answer = {
            "decision": "omit" if index == 2 else "keep",
            "reason": "private_guidance" if index == 2 else "grounded_or_nonfactual",
            "original_line_index": 0 if index == 2 else None,
        }
        if state.failure == "changed_quote":
            answer["original_line_index"] = 99
        raw = json.dumps(answer, ensure_ascii=False)
        if state.failure == "duplicate_key":
            raw = raw[:-1] + ', "decis\\u0069on": "keep"}'
        payload = {
            "id": f"new-causal-response-{index}",
            "choices": [
                {
                    "finish_reason": "length" if state.failure == "length" else "stop",
                    "message": {"content": raw, "reasoning_content": "UNUSED_SELECTOR_EXPLANATION"},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        }
        if state.failure == "missing_usage":
            payload.pop("usage")
        if state.failure == "two_choices":
            payload["choices"].append(deepcopy(payload["choices"][0]))
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(
        ProviderCapture,
        "client",
        lambda self: CapturedClient(self, transport=httpx.MockTransport(respond)),
    )

    def token_template(*args: object, **kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": list(range(state.tokens)), "attention_mask": list(range(state.tokens))}

    tokenizer = SimpleNamespace(apply_chat_template=token_template)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)),
    )
    return state


def select(fixture: SimpleNamespace) -> tuple[list[dict], dict]:
    return asyncio.run(
        select_causal_retention(
            fixture.config,
            fixture.task,
            fixture.original,
            fixture.output,
            source_policy=fixture.source_policy,
            selector_policy=fixture.selector_policy,
        )
    )


def audit(fixture: SimpleNamespace) -> tuple[list[dict], dict]:
    return audit_causal_retention(
        fixture.config,
        fixture.task,
        fixture.original,
        fixture.output,
        source_policy=fixture.source_policy,
        selector_policy=fixture.selector_policy,
    )


def test_causal_selection_preserves_every_original_value_except_whole_selected_fields(
    fixture: SimpleNamespace,
) -> None:
    before = deepcopy(fixture.original)
    projected, manifest = select(fixture)
    expected = deepcopy(before)
    del expected[2]["reasoning_content"]
    assert projected == expected
    assert fixture.original == before
    assert projected[-1] == before[-1]
    assert [row["message_index"] for row in manifest["omitted_original_fields"]] == [2]
    assert manifest["text_rewritten"] is False
    assert manifest["training_qualified"] is False
    assert (
        manifest["omitted_original_fields"][0]["original_quote"]
        == "The reference adds a value.\r\n"
    )
    assert audit(fixture) == (projected, manifest)
    assert len(fixture.requests) == 3
    for request in fixture.requests:
        target = json.loads(request["messages"][1]["content"])["target_original_thinking"]
        text = "".join(line["text"] for line in target["numbered_lines"])
        assert request["response_format"]["json_schema"]["schema"] == thought_verdict_schema(text)
        assert request["max_tokens"] == 2048
        assert all(
            value not in json.dumps(request)
            for value in [
                "WITHHELD_TEST_LABEL",
                "PRIVATE_PATCH_PAYLOAD",
                "UNUSED_SELECTOR_EXPLANATION",
            ]
        )
    first, second, third = [json.loads(r["messages"][1]["content"]) for r in fixture.requests]
    assert first["earlier_public_prefix"] == before[:2]
    assert "FIRST_PENDING_ACTION" not in json.dumps(first)
    assert "ACTUAL_SOURCE" not in json.dumps(first)
    assert "SECOND_PENDING_ACTION" not in json.dumps(second)
    assert "ACTUAL_CHECK_PASSED" not in json.dumps(second)
    assert "FUTURE_FINAL_THOUGHT" not in json.dumps(second)
    assert "The reference adds a value." not in json.dumps(second)
    assert "ACTUAL_SOURCE" in json.dumps(second)
    assert third["earlier_public_prefix"] == expected[:6]
    assert "ACTUAL_CHECK_PASSED" in json.dumps(third)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "reordered",
        "wrong_hash",
        "invented_quote",
        "changed_action",
        "changed_observation",
        "changed_final",
    ],
)
def test_whole_field_projection_refuses_incomplete_or_changed_original_binding(
    fixture: SimpleNamespace,
    mutation: str,
) -> None:
    select(fixture)
    payload = json.loads((fixture.output / "plan.json").read_bytes())
    source = deepcopy(fixture.original)
    if mutation == "missing":
        payload["decisions"].pop()
    elif mutation == "duplicate":
        payload["decisions"][1] = payload["decisions"][0]
    elif mutation == "reordered":
        payload["decisions"].reverse()
    elif mutation == "wrong_hash":
        payload["decisions"][0]["original_utf8_sha256"] = "b" * 64
    elif mutation == "invented_quote":
        payload["decisions"][0]["original_quote"] = "Absent original text."
    elif mutation == "changed_action":
        source[2]["tool_calls"][0]["function"]["arguments"] = "Other action"
    elif mutation == "changed_observation":
        source[3]["content"] = "Other observation"
    else:
        source[-1]["content"] = "Other final"
    with pytest.raises(ValueError, match="Causal retention"):
        apply_causal_retention(source, CausalRetentionPlan.model_validate(payload))


@pytest.mark.parametrize(
    "mutation",
    [
        "task",
        "issue",
        "policy",
        "source",
        "request",
        "answer",
        "provider",
        "decision",
        "plan",
        "manifest",
        "extra_stage",
    ],
)
def test_auditor_refuses_changed_task_context_provider_or_projection(
    fixture: SimpleNamespace,
    mutation: str,
) -> None:
    select(fixture)
    stage = fixture.output / "field-2"
    if mutation == "task":
        fixture.task["base_commit"] = "b" * 40
    elif mutation == "issue":
        fixture.task["problem_statement"] += " Future obligation."
    elif mutation == "policy":
        fixture.selector_policy += " New rule."
    elif mutation == "source":
        fixture.original[3]["content"] += " FUTURE_OBSERVATION"
    elif mutation == "extra_stage":
        (fixture.output / "field-100").mkdir()
    elif mutation == "provider":
        path = stage / "provider.jsonl.gz"
        with gzip.open(path, "rt") as f:
            value = json.loads(f.readline())
        value["response"]["choices"][0]["message"]["content"] = "Changed model answer"
        with gzip.open(path, "wt") as f:
            f.write(json.dumps(value) + "\n")
    else:
        files = {
            "request": stage / "effective_request.json",
            "answer": stage / "answer.txt",
            "decision": stage / "decision.json",
            "plan": fixture.output / "plan.json",
            "manifest": fixture.output / "retention-manifest.json",
        }
        path = files[mutation]
        if mutation == "answer":
            path.write_text("Rewritten answer")
        else:
            value = json.loads(path.read_bytes())
            value["undeclared"] = "FUTURE_OBSERVATION"
            path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match=r"changed|differs|coverage|Extra inputs"):
        audit(fixture)


@pytest.mark.parametrize(
    "failure", ["missing_usage", "length", "two_choices", "changed_quote", "duplicate_key"]
)
def test_selector_stops_once_and_retains_partial_cost_without_repair_or_retry(
    fixture: SimpleNamespace,
    failure: str,
) -> None:
    fixture.failure = failure
    with pytest.raises(ValueError, match=r"Causal retention"):
        select(fixture)
    assert len(fixture.requests) == 1
    assert (fixture.output / "field-2/provider.jsonl.gz").exists()
    assert (fixture.output / "field-2/usage.json").exists()
    assert json.loads((fixture.output / "status.json").read_bytes()) == {
        "complete": False,
        "completed_fields": [],
        "training_qualified": False,
    }
    assert not (fixture.output / "plan.json").exists()
    with pytest.raises(FileExistsError):
        select(fixture)
    assert len(fixture.requests) == 1


def test_full_context_guard_counts_input_ids_without_dropping_any_evidence(
    fixture: SimpleNamespace,
) -> None:
    fixture.tokens = fixture.config.teacher_context_tokens
    with pytest.raises(ValueError, match="context exceeds"):
        select(fixture)
    assert not fixture.requests


@pytest.mark.parametrize("boundary", [True, 1, 8])
def test_prefix_request_refuses_unavailable_boundaries(
    fixture: SimpleNamespace, boundary: int
) -> None:
    plan = CausalRetentionPlan(
        schema_version="causal_whole_thought_retention_v1",
        source_messages_sha256=json_digest(fixture.original),
        decisions=[],
    )
    with pytest.raises(ValueError, match="prefix boundary"):
        apply_causal_retention(fixture.original, plan, before_message=boundary)


def test_a_consistent_keep_decision_does_not_certify_an_invented_fact(
    fixture: SimpleNamespace,
) -> None:
    original = fixture.original[:3]
    original[2] = {
        "role": "assistant",
        "reasoning_content": "An invented library always passes every test.",
        "content": "Unchanged final.",
    }
    field = original[2]["reasoning_content"]
    choice = BoundThoughtVerdict(
        message_index=2,
        original_utf8_sha256=thought_digest(field),
        original_quote="",
        verdict=ThoughtVerdict(
            decision="keep", reason="grounded_or_nonfactual", original_line_index=None
        ),
    )
    projected, manifest = apply_causal_retention(
        original,
        CausalRetentionPlan(
            schema_version="causal_whole_thought_retention_v1",
            source_messages_sha256=json_digest(original),
            decisions=[choice],
        ),
    )
    assert projected == original
    assert manifest["data_consistency_not_semantic_truth_or_origin_authentication"] is True
    assert manifest["training_qualified"] is False


def test_future_decision_cannot_be_used_to_construct_an_earlier_selector_request(
    fixture: SimpleNamespace,
) -> None:
    choice = BoundThoughtVerdict(
        message_index=4,
        original_utf8_sha256=thought_digest(fixture.original[4]["reasoning_content"]),
        original_quote="",
        verdict=ThoughtVerdict(
            decision="keep", reason="grounded_or_nonfactual", original_line_index=None
        ),
    )
    with pytest.raises(ValueError, match="original order"):
        causal_retention_request(
            fixture.config,
            fixture.task,
            fixture.original,
            [choice],
            2,
            source_policy=fixture.source_policy,
            selector_policy=fixture.selector_policy,
        )


def test_malformed_thinking_and_excess_field_count_refuse(fixture: SimpleNamespace) -> None:
    fixture.original[2]["reasoning_content"] = None
    with pytest.raises(ValueError, match="must be text"):
        thought_fields(fixture.original)
    with pytest.raises(ValueError, match="sixty"):
        thought_fields([{"role": "assistant", "reasoning_content": "Original"}] * 61)


@pytest.mark.parametrize("index", [True, -1, 1.0, "0", None])
def test_omission_line_has_strict_original_integer_type(index: object) -> None:
    with pytest.raises(ValueError, match=r"original_line_index|requires an original line"):
        ThoughtVerdict.model_validate(
            {"decision": "omit", "reason": "unestablished_fact", "original_line_index": index}
        )


def test_wire_line_options_preserve_crlf_and_exclude_blank_original_lines(
    fixture: SimpleNamespace,
) -> None:
    text = "\r\nFirst claim.\r\n\r\nSecond claim.\n"
    schema = thought_verdict_schema(text)
    assert schema["anyOf"][1]["properties"]["original_line_index"]["enum"] == [1, 3]
    fixture.original[2]["reasoning_content"] = text
    with pytest.raises(ValueError, match="not original substantive text"):
        select(fixture)  # The mock deliberately chooses blank line0; runtime also refuses it.
    assert len(fixture.requests) == 1
    with pytest.raises(ValueError, match="substantive text"):
        thought_verdict_schema("\r\n ")


def test_no_substantive_thinking_never_calls_a_selector_or_certifies_quality(
    fixture: SimpleNamespace,
) -> None:
    for message in fixture.original:
        if "reasoning_content" in message:
            message["reasoning_content"] = "\r\n "
    assert not thought_fields(fixture.original)
    with pytest.raises(ValueError, match="requires original thinking"):
        select(fixture)
    assert not fixture.requests
