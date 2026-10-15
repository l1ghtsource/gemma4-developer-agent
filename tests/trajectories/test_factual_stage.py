import json

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import ExecutedResultQuote, PublicFactQuote, factual_request
from gemma4_agent.trajectories.factual_stage import (
    CausalEvidenceBrief,
    EvidenceNote,
    evidence_brief_request,
    validate_evidence_brief,
    with_evidence_notes,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def messages() -> list[dict]:
    return [
        {"role": "system", "content": "PRIVATE_POLICY_NOT_SOURCE"},
        {"role": "user", "content": "Return a prefixed value."},
        {
            "role": "assistant",
            "reasoning_content": "PRIOR_ASSERTION_WITHHELD",
            "tool_calls": [
                {
                    "id": "run",
                    "function": {
                        "name": "run_command",
                        "arguments": '{"command":"printf prefix-value"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "run",
            "name": "run_command",
            "content": '{"status":"ok","stdout":"prefix-value","exit_code":0}',
        },
        {"role": "assistant", "content": "PENDING_ASSERTION_WITHHELD"},
        {"role": "tool", "name": "read_file", "content": "FUTURE_SOURCE_WITHHELD"},
    ]


def test_brief_excludes_all_assertions_future_and_unexecuted_proposals(
    messages: list[dict],
) -> None:
    request = evidence_brief_request(messages, 4)
    text = json.dumps(request)
    assert not any(
        word in text
        for word in ["PRIVATE_POLICY", "PRIOR_ASSERTION", "PENDING_ASSERTION", "FUTURE_SOURCE"]
    )
    assert "printf prefix-value" in text
    assert "m3-command" in text
    assert "m3-command" not in json.dumps(evidence_brief_request(messages, 2))
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    assert all(
        v["properties"]["message_index"]["const"] < 4
        for v in schema["$defs"]["PublicFactQuote"]["anyOf"]
    )


@pytest.mark.parametrize("index", [None, 1, 3, 8])
def test_brief_requires_an_actual_response_boundary(
    messages: list[dict], index: int | None
) -> None:
    with pytest.raises(ValueError, match="causal response boundary"):
        evidence_brief_request(messages, index)


def test_notes_cannot_invent_source_ranges_or_execution_pairs(messages: list[dict]) -> None:
    quote = PublicFactQuote(
        message_index=3,
        source_id="m3-command",
        executed_result=ExecutedResultQuote(source_id="m3-s1", first_line=1, last_line=1),
    )
    brief = CausalEvidenceBrief(
        notes=[
            EvidenceNote(
                evidence=[quote], description="The real command printed the displayed string."
            )
        ],
        limitations="No repository source observed.",
    )
    validate_evidence_brief(brief, messages, 4)
    quote.executed_result = ExecutedResultQuote(source_id="m1-s0", first_line=1, last_line=1)
    with pytest.raises(ValueError, match="own actual result"):
        validate_evidence_brief(brief, messages, 4)
    quote.executed_result = None
    with pytest.raises(ValueError, match="own actual result"):
        validate_evidence_brief(brief, messages, 4)
    quote.source_id = "m3-s1"
    quote.last_line = 99
    with pytest.raises(ValueError, match="range is unavailable"):
        validate_evidence_brief(brief, messages, 4)
    quote.source_id = "m5-s0"
    quote.message_index = 5
    quote.last_line = 1
    with pytest.raises(ValueError, match="unavailable"):
        validate_evidence_brief(brief, messages, 4)


def test_critic_notes_cannot_become_source_or_executable_headers(messages: list[dict]) -> None:
    baseline = json.loads(
        factual_request("issue", messages, "policy", message_index=4)[1]["content"]
    )
    annotated = json.loads(
        with_evidence_notes(
            factual_request("issue", messages, "policy", message_index=4),
            {
                "notes": [{"description": "def invented(arg):"}],
                "limitations": "Untrusted note.",
            },
        )[1]["content"]
    )
    assert annotated["indexed_public_evidence"] == baseline["indexed_public_evidence"]
    assert annotated["indexed_python_headers"] == baseline["indexed_python_headers"]
    assert annotated["indexed_prefix_operations"] == baseline["indexed_prefix_operations"]
    assert annotated["public_trajectory"] == baseline["public_trajectory"]
    assert "invented" not in json.dumps(annotated["indexed_python_headers"])
