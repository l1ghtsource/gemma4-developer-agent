import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.assertion_language import literal_navigation_hypothesis
from gemma4_agent.trajectories.assertion_review import (
    assertion_review_request,
    assertion_scope_context,
    require_assertion_acceptance,
)
from gemma4_agent.trajectories.assertion_scope import assertion_scope_request
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import FactualRejection, factual_request, indexed_assertions
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def review_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "PASSIVE_INSTRUCTIONS: inspect actual output."},
        {"role": "user", "content": "Investigate the reported package behavior."},
        {
            "role": "assistant",
            "content": "UNTRUSTED_EARLIER_ASSISTANT",
            "tool_calls": [
                {
                    "id": "completed-probe",
                    "function": {"name": "run_command", "arguments": '{"command":"probe"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "completed-probe",
            "name": "run_command",
            "content": json.dumps(
                {"status": "ok", "stdout": "release 5.7\n", "stderr": "", "exit_code": 0}
            ),
        },
        {
            "role": "assistant",
            "content": "Package 5.7?",
            "tool_calls": [
                {
                    "id": "pending-probe",
                    "function": {
                        "name": "run_command",
                        "arguments": '{"command":"PENDING_ACTION"}',
                    },
                }
            ],
        },
        {"role": "tool", "content": "FUTURE_OBSERVATION"},
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Package 5.7?",
        "I will inspect the parser next.",
        "The parser caches every response.",
        "On base, the command raised KeyError('missing').",
        "The command exited with code 7.",
        "Only the stated examples can match.",
        "The prefix is innermost.",
        "In source.py probably.",
        "Check one file. Then run the suite.",
        "The command exited with code 7.\r\nRun it again later.",
    ],
)
def test_assessor_keeps_every_fragment_without_exposing_probe_eligibility(
    review_messages: list[dict[str, Any]], text: str
) -> None:
    review_messages[4]["content"] = text
    original = deepcopy(review_messages)
    indexed = [row for row in indexed_assertions(review_messages) if row["message_index"] == 4]
    request = assertion_review_request(review_messages, 4)
    payload = json.loads(request[-1]["content"])
    expected = []
    for row in indexed:
        item = {key: row[key] for key in ["source_id", "message_index", "text"]}
        if literal_navigation_hypothesis(row["text"]):
            item["nonfactual_syntax"] = "path_only_navigation_hypothesis_v1"
        expected.append(item)
    assert payload["assertions"] == expected
    assert "eligible_kinds" not in json.dumps(request)
    assert review_messages == original
    assert indexed_assertions(review_messages) == indexed_assertions(original)


@pytest.mark.parametrize("text", ["Package 5.7?", "The parser caches every response."])
def test_empty_probe_list_drops_neither_questions_nor_unobserved_factual_claims(
    review_messages: list[dict[str, Any]], text: str
) -> None:
    review_messages[4]["content"] = text
    indexed = indexed_assertions(review_messages)[-1]
    assert indexed["eligible_kinds"] == []
    payload = json.loads(assertion_review_request(review_messages, 4)[-1]["content"])
    assert payload["assertions"] == [
        {"source_id": "a4-content-0", "message_index": 4, "text": text}
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Package 5.7?",
        "The parser caches every response.",
        "The command exited with code 7.",
        "In source.py probably.",
    ],
)
def test_removed_probe_metadata_does_not_change_response_wire(
    review_messages: list[dict[str, Any]], text: str
) -> None:
    review_messages[4]["content"] = text
    request = assertion_review_request(review_messages, 4)
    with_metadata = deepcopy(request)
    payload = json.loads(with_metadata[-1]["content"])
    indexed = {row["source_id"]: row for row in indexed_assertions(review_messages)}
    for row in payload["assertions"]:
        row["eligible_kinds"] = indexed[row["source_id"]]["eligible_kinds"]
    with_metadata[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    assert stage_response_format(config, request) == stage_response_format(config, with_metadata)


def test_assessor_context_and_main_compiler_probe_binding_remain_independent(
    review_messages: list[dict[str, Any]],
) -> None:
    review_messages[4]["content"] = "The command exited with code 7. Check it again."
    context = assertion_scope_context(review_messages, 4)
    assert context["assertions"][0]["eligible_kinds"] == ["tool_exit"]
    main = json.loads(
        factual_request("Investigate the behavior.", review_messages, "POLICY", message_index=4)[
            -1
        ]["content"]
    )
    assert main["indexed_assertions"] == [
        {key: row[key] for key in ["source_id", "message_index", "text"]}
        for row in context["assertions"]
    ]
    assert "eligible_kinds" not in json.dumps(main)
    assert main["indexed_assertions"][0]["text"] == "The command exited with code 7."
    payload = json.loads(assertion_review_request(review_messages, 4)[-1]["content"])
    assert "eligible_kinds" not in json.dumps(payload["assertions"])
    assert "release 5.7" in json.dumps(payload["evidence_sources"])
    assert "UNTRUSTED_EARLIER_ASSISTANT" in json.dumps(payload["prior_assistant_scope_context"])
    assert "UNTRUSTED_EARLIER_ASSISTANT" not in json.dumps(payload["evidence_sources"])
    assert not any(
        value in json.dumps(payload) for value in ["PENDING_ACTION", "FUTURE_OBSERVATION"]
    )
    assert "eligible_kinds" not in json.dumps(assertion_scope_request(review_messages, 4))


@pytest.mark.parametrize("status", ["unestablished", "contradicted"])
def test_raw_independent_refusal_is_preserved_even_when_explanation_calls_it_a_question(
    review_messages: list[dict[str, Any]], tmp_path: Path, status: str
) -> None:
    payload = json.loads(assertion_review_request(review_messages, 4)[-1]["content"])
    source = next(
        row
        for row in payload["evidence_sources"]
        if row["message_index"] == 3 and "release 5.7" in json.dumps(row["lines"])
    )
    raw = json.dumps(
        {
            "assessments": [
                {
                    "claim_source_id": "a4-content-0",
                    "status": status,
                    "evidence": [
                        {
                            "message_index": 3,
                            "source_id": source["source_id"],
                            "first_line": 1,
                            "last_line": 1,
                        }
                    ],
                    "explanation": "This synthetic answer calls the text a question but deliberately retains a refusal status.",
                }
            ]
        }
    )
    answer = tmp_path / "answer.txt"
    answer.write_text(raw)
    with pytest.raises(FactualRejection, match="Independent assertion review refused"):
        require_assertion_acceptance(review_messages, tmp_path, message_index=4)
    assert answer.read_text() == raw
