import json
from copy import deepcopy
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.process_graph import WindowAssessment, private_graph_request
from gemma4_agent.trajectories.process_graph_evidence import (
    IndexedGraphEvidence,
    graph_assessment_context,
    resolve_graph_evidence,
)


@pytest.fixture
def evidence_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Private instructions are not public evidence."},
        {"role": "user", "content": "Change the observed value.\r\nPreserve the other setting."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "A proposed interpretation is not an observation.",
            "tool_calls": [
                {"id": "r", "function": {"name": "read_file", "arguments": '{"filepath":"a.py"}'}}
            ],
        },
        {
            "role": "tool",
            "name": "read_file",
            "tool_call_id": "r",
            "content": json.dumps({"status": "ok", "content": 'value = "old"\r\nother = "λ"\r\n'}),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "p", "function": {"name": "run_command", "arguments": '{"command":"probe"}'}}
            ],
        },
        {
            "role": "tool",
            "name": "run_command",
            "tool_call_id": "p",
            "content": json.dumps({"status": "ok", "stdout": "Observed old value", "exit_code": 0}),
        },
    ]


def assessment_request(messages: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "public_messages": messages,
        "new_messages_start": 2,
        **graph_assessment_context(messages, 2),
    }
    return private_graph_request(
        CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
        "Private assessment policy",
        "assessment",
        payload,
        4096,
    )


def assessment_answer() -> dict[str, Any]:
    return {
        "established": [],
        "grounding": {
            "m2": {
                "assistant_index": 2,
                "grounded": True,
                "reason": "A navigation intention, not an observed claim.",
                "evidence": [],
            },
            "m4": {
                "assistant_index": 4,
                "grounded": True,
                "reason": "The actual source was displayed before this probe.",
                "evidence": [{"source_id": "m3-s1", "first_line": 1, "last_line": 2}],
            },
        },
    }


def test_schema_requires_empty_thinking_rows_and_preserves_original_fields(
    evidence_messages: list[dict[str, Any]],
) -> None:
    original = deepcopy(evidence_messages)
    request = assessment_request(evidence_messages)
    schema = request["response_format"]["json_schema"]["schema"]
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(assessment_answer())
    assert schema["properties"]["grounding"]["required"] == ["m2", "m4"]
    assert request["response_format"]["json_schema"]["name"] == "process_graph_assessment_v2"
    assert evidence_messages == original
    context = graph_assessment_context(evidence_messages, 2)
    assert all(row["role"] in {"user", "tool"} for row in context["indexed_public_evidence"])
    assert all(row["source_kind"] == "observation" for row in context["indexed_public_evidence"])
    assert "m5-command" not in json.dumps(context)
    assert "Private instructions" not in json.dumps(context)
    assert "proposed interpretation" not in json.dumps(context["indexed_public_evidence"])


def test_assessment_routes_exact_assistant_objects_including_empty_native_fields(
    evidence_messages: list[dict[str, Any]],
) -> None:
    evidence_messages[4]["reasoning_content"] = ""
    original = deepcopy(evidence_messages)
    context = graph_assessment_context(evidence_messages, 2)
    assert context["public_message_index"] == [
        {"message_index": i, "role": m["role"]} for i, m in enumerate(original)
    ]
    for index in [2, 4]:
        target = context["grounding_scopes"][f"m{index}"]
        assert target["original_assistant_message"] == original[index]
        assert target["original_assistant_message"] is not evidence_messages[index]
    context["grounding_scopes"]["m2"]["original_assistant_message"]["tool_calls"][0]["function"][
        "arguments"
    ] = "invented"
    assert evidence_messages == original


@pytest.mark.parametrize("fault", ["neighbor", "filled_empty_reasoning", "index_role", "extra_row"])
def test_target_metadata_cannot_borrow_neighboring_reasoning_or_change_original_indices(
    evidence_messages: list[dict[str, Any]], fault: str
) -> None:
    payload = json.loads(assessment_request(evidence_messages)["messages"][1]["content"])
    scopes = payload["grounding_scopes"]
    if fault == "neighbor":
        scopes["m4"]["original_assistant_message"] = scopes["m2"]["original_assistant_message"]
    elif fault == "filled_empty_reasoning":
        scopes["m4"]["original_assistant_message"]["reasoning_content"] = "Borrowed reasoning"
    elif fault == "index_role":
        payload["public_message_index"][3]["role"] = "assistant"
    else:
        scopes["m3"] = deepcopy(scopes["m4"])
    with pytest.raises(ValueError, match="differs from original"):
        private_graph_request(
            CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
            "Private assessment policy",
            "assessment",
            payload,
            4096,
        )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_row",
        "extra_row",
        "wrong_index",
        "future",
        "unknown_source",
        "retyped_quote",
        "range",
    ],
)
def test_schema_refuses_unbound_or_incomplete_assessment(
    evidence_messages: list[dict[str, Any]], fault: str
) -> None:
    schema = assessment_request(evidence_messages)["response_format"]["json_schema"]["schema"]
    answer = assessment_answer()
    if fault == "missing_row":
        del answer["grounding"]["m4"]
    elif fault == "extra_row":
        answer["grounding"]["m6"] = deepcopy(answer["grounding"]["m4"])
    elif fault == "wrong_index":
        answer["grounding"]["m4"]["assistant_index"] = 2
    elif fault == "future":
        answer["grounding"]["m2"]["evidence"] = answer["grounding"]["m4"]["evidence"]
    elif fault == "unknown_source":
        answer["grounding"]["m4"]["evidence"][0]["source_id"] = "m999-s0"
    elif fault == "retyped_quote":
        answer["grounding"]["m4"]["evidence"][0]["quote"] = "value ... other"
    else:
        answer["grounding"]["m4"]["evidence"][0]["last_line"] = 999
    assert list(Draft202012Validator(schema).iter_errors(answer))


def test_references_resolve_exact_original_crlf_unicode_lines(
    evidence_messages: list[dict[str, Any]],
) -> None:
    evidence = IndexedGraphEvidence(source_id="m3-s1", first_line=1, last_line=2)
    index, quote = resolve_graph_evidence(evidence, evidence_messages, 4)
    assert index == 3
    assert quote == 'value = "old"\r\nother = "λ"\r\n'
    assert "quote" not in evidence.model_dump()


@pytest.mark.parametrize("source", ["m0-s0", "m2-s0", "m99-s0", "m5-s1"])
def test_runtime_also_refuses_nonobservations_and_future_sources(
    evidence_messages: list[dict[str, Any]], source: str
) -> None:
    with pytest.raises(ValueError, match="Graph evidence"):
        resolve_graph_evidence(
            IndexedGraphEvidence(source_id=source, first_line=1, last_line=1),
            evidence_messages,
            4,
        )


def test_reversed_ranges_are_refused_without_repair(
    evidence_messages: list[dict[str, Any]],
) -> None:
    with pytest.raises(ValueError, match="Indexed evidence"):
        resolve_graph_evidence(
            IndexedGraphEvidence(source_id="m3-s1", first_line=2, last_line=1), evidence_messages, 4
        )


def test_evidence_metadata_cannot_replace_original_observation(
    evidence_messages: list[dict[str, Any]],
) -> None:
    request = assessment_request(evidence_messages)
    payload = json.loads(request["messages"][1]["content"])
    payload["indexed_public_evidence"][0]["lines"][0]["text"] = "Invented evidence"
    with pytest.raises(ValueError, match="differs from original"):
        private_graph_request(
            CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
            "Private policy",
            "assessment",
            payload,
            4096,
        )


def test_json_key_order_does_not_change_required_coverage() -> None:
    answer = assessment_answer()
    answer["grounding"] = dict(reversed(list(answer["grounding"].items())))
    parsed = WindowAssessment.model_validate(answer)
    assert set(parsed.grounding) == {"m2", "m4"}
