import json
from copy import deepcopy

import pytest

from gemma4_agent.trajectories.assertion_review import AssertionReview, validate_assertion_review
from gemma4_agent.trajectories.factual import (
    PublicFactQuote,
    SupportedPublicFact,
    indexed_assertions,
    indexed_public_evidence,
    validate_supported_fact,
)
from gemma4_agent.trajectories.factual_stage import (
    CausalEvidenceBrief,
    EvidenceNote,
    validate_evidence_brief,
)


@pytest.fixture(params=["\n", "\r\n"], ids=["lf", "crlf"])
def messages(request: pytest.FixtureRequest) -> list[dict]:
    ending = request.param
    output = ending.join(["", "\t \u00a0", "visible-result", " ", ""])
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Print the visible result."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "actual-command",
                    "function": {
                        "name": "run_command",
                        "arguments": json.dumps({"command": "printf visible-result"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "actual-command",
            "name": "run_command",
            "content": json.dumps({"status": "ok", "stdout": output, "exit_code": 0}),
        },
        {"role": "assistant", "content": "The command produced the displayed string."},
    ]


def validate(reader: str, proof: PublicFactQuote, messages: list[dict]) -> None:
    explanation = "The original command and selected actual result provide this evidence."
    if reader == "supported_fact":
        validate_supported_fact(
            SupportedPublicFact(
                message_index=4,
                claim_quote=messages[4]["content"],
                evidence=[proof],
                derivation=explanation,
            ),
            messages,
        )
    elif reader == "brief":
        validate_evidence_brief(
            CausalEvidenceBrief(
                notes=[EvidenceNote(evidence=[proof], description=explanation)], limitations=""
            ),
            messages,
            4,
        )
    else:
        assertion = next(row for row in indexed_assertions(messages) if row["message_index"] == 4)
        validate_assertion_review(
            AssertionReview(
                assessments=[
                    {
                        "claim_source_id": assertion["source_id"],
                        "status": "supported",
                        "evidence": [proof],
                        "explanation": explanation,
                    }
                ]
            ),
            messages,
            4,
        )


@pytest.mark.parametrize("reader", ["supported_fact", "brief", "assertion"])
def test_bundled_result_requires_nonempty_text_without_changing_source_or_valid_spans(
    reader: str, messages: list[dict]
) -> None:
    original = deepcopy(messages)
    sources = indexed_public_evidence(messages[:4])
    result = next(
        row
        for row in sources
        if row["source_kind"] == "observation"
        and [line["text"] for line in row["lines"]] == ["", "\t \u00a0", "visible-result", " "]
    )
    for first in range(1, 5):
        for last in range(first, 5):
            proof = PublicFactQuote.model_validate(
                {
                    "message_index": 3,
                    "source_id": "m3-command",
                    "first_line": 1,
                    "last_line": 1,
                    "executed_result": {
                        "source_id": result["source_id"],
                        "first_line": first,
                        "last_line": last,
                    },
                }
            )
            if first <= 3 <= last:
                validate(reader, proof, messages)
            else:
                with pytest.raises(ValueError, match="result needs nonempty evidence"):
                    validate(reader, proof, messages)
    assert messages == original
