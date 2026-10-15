import asyncio
import json
from pathlib import Path

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    ExecutedResultQuote,
    FactualClaim,
    PublicFactQuote,
    SupportedPublicFact,
    factual_request,
    indexed_public_evidence,
    validate_fact,
    validate_supported_fact,
)
from gemma4_agent.trajectories.factual_reviews import audit_facts, factual_scopes, review_facts
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def execution_messages() -> list[dict]:
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Check arithmetic."},
        {
            "role": "assistant",
            "content": "Run the assertion.",
            "tool_calls": [
                {
                    "id": "actual-check",
                    "type": "function",
                    "function": {
                        "name": "run_command",
                        "arguments": json.dumps(
                            {"command": "python -c 'assert 1 + 1 == 2; print(\"ok\")'"}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "name": "run_command",
            "tool_call_id": "actual-check",
            "content": json.dumps({"status": "ok", "stdout": "ok\n", "exit_code": 0}),
        },
        {"role": "assistant", "content": "The assertion passed."},
    ]


def test_pending_review_cannot_see_its_future_result(execution_messages: list[dict]) -> None:
    payload = json.loads(
        factual_request("issue", execution_messages, "policy", message_index=2)[1]["content"]
    )
    assert len(payload["public_trajectory"]) == 3
    assert all(row["message_index"] < 2 for row in payload["indexed_public_evidence"])
    assert not any(
        row["source_kind"] == "executed_argument" for row in payload["indexed_public_evidence"]
    )


def test_executed_arguments_require_the_actual_completed_tool_identity(
    execution_messages: list[dict],
) -> None:
    sources = indexed_public_evidence(execution_messages)
    command = next(row for row in sources if row["source_kind"] == "executed_argument")
    assert command["source_id"] == "m3-command"
    assert command["action_message_index"] == 2
    assert command["tool_call_id"] == "actual-check"
    execution_messages[3]["tool_call_id"] = "unmatched"
    assert not any(
        row["source_kind"] == "executed_argument"
        for row in indexed_public_evidence(execution_messages)
    )


def test_guard_refusal_is_not_executed_command_evidence(execution_messages: list[dict]) -> None:
    execution_messages[3]["content"] = json.dumps({"status": "error", "error_type": "WriteDenied"})
    assert not any(
        row["source_kind"] == "executed_argument"
        for row in indexed_public_evidence(execution_messages)
    )


@pytest.mark.parametrize("code", [0, 1, -9])
def test_legacy_flat_completed_result_keeps_real_command_pair_without_inventing_status(
    execution_messages: list[dict], code: int
) -> None:
    result = {"stdout": "ok\n", "stderr": "", "exit_code": code}
    execution_messages[3]["content"] = json.dumps(result)
    source = next(
        row
        for row in indexed_public_evidence(execution_messages)
        if row["source_kind"] == "executed_argument"
    )
    assert source["tool_call_id"] == "actual-check"
    assert source["message_index"] == 3
    assert json.loads(execution_messages[3]["content"]) == result


@pytest.mark.parametrize(
    "fields",
    [{"exit_code": True}, {"error_type": "WriteDenied"}, {"status": "error"}, {"stderr": None}],
)
def test_incomplete_or_refused_legacy_result_cannot_become_execution(
    execution_messages: list[dict], fields: dict
) -> None:
    execution_messages[3]["content"] = json.dumps(
        {"stdout": "ok", "stderr": "", "exit_code": 0, **fields}
    )
    assert not any(
        row["source_kind"] == "executed_argument"
        for row in indexed_public_evidence(execution_messages)
    )


def test_argument_alone_does_not_prove_the_result(execution_messages: list[dict]) -> None:
    fact = SupportedPublicFact(
        message_index=4,
        claim_quote="The assertion passed.",
        evidence=[PublicFactQuote(message_index=3, source_id="m3-command")],
        derivation="The unchanged actual assertion command and result support this statement.",
    )
    with pytest.raises(ValueError, match="paired real result"):
        validate_supported_fact(fact, execution_messages)
    fact.evidence.append(PublicFactQuote(message_index=3, source_id="m3-s1"))
    validate_supported_fact(fact, execution_messages)


def test_bundled_result_requires_the_same_actual_call_and_bounded_lines(
    execution_messages: list[dict],
) -> None:
    evidence = PublicFactQuote(
        message_index=3,
        source_id="m3-command",
        executed_result=ExecutedResultQuote(source_id="m3-s1", first_line=1, last_line=1),
    )
    fact = SupportedPublicFact(
        message_index=4,
        claim_quote="The assertion passed.",
        evidence=[evidence],
        derivation="The actual completed command asserted the expression and returned ok.",
    )
    validate_supported_fact(fact, execution_messages)
    evidence.executed_result = ExecutedResultQuote(source_id="m1-s0", first_line=1, last_line=1)
    with pytest.raises(ValueError, match="different call"):
        validate_supported_fact(fact, execution_messages)
    evidence.executed_result = ExecutedResultQuote(
        source_id="m3-command", first_line=1, last_line=1
    )
    with pytest.raises(ValueError, match="different call"):
        validate_supported_fact(fact, execution_messages)
    evidence.executed_result = ExecutedResultQuote(source_id="m3-s1", first_line=1, last_line=2)
    with pytest.raises(ValueError, match="unavailable"):
        validate_supported_fact(fact, execution_messages)
    evidence.source_id = "m3-s1"
    with pytest.raises(ValueError, match="Only an actual executed"):
        validate_supported_fact(fact, execution_messages)


def test_factual_wire_binds_command_and_result_citations_to_actual_sources(
    execution_messages: list[dict],
) -> None:
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    request = factual_request("issue", execution_messages, "policy", message_index=4)
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    variants = schema["$defs"]["PublicFactQuote"]["anyOf"]
    for variant in variants:
        fields = variant["properties"]
        source = fields["source_id"]["const"]
        index = fields["message_index"]["const"]
        assert source.startswith(f"m{index}-")
        assert fields["first_line"]["minimum"] == 1
        assert fields["last_line"]["maximum"] == 1
        if source == "m3-command":
            results = fields["executed_result"]["anyOf"]
            assert {r["properties"]["source_id"]["const"] for r in results} == {
                "m3-s0",
                "m3-s1",
                "m3-s2",
            }
            assert all(r["properties"]["last_line"]["maximum"] == 1 for r in results)
        else:
            assert fields["executed_result"] == {"type": "null"}


def test_generated_command_is_not_observed_repository_source(
    execution_messages: list[dict],
) -> None:
    execution_messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": "python -c 'def fun(arg): pass'"}
    )
    execution_messages[4]["content"] = "The function fun has regular parameter arg."
    claim = FactualClaim(
        message_index=4,
        claim_quote=execution_messages[4]["content"],
        evidence_indices=[3],
        kind="python_signature",
        source_quote="def fun(arg): pass",
        function_name="fun",
        expected_posonly=[],
        expected_regular=["arg"],
        expected_kwonly=[],
        expected_exit_code=None,
        expected_test_counts={},
        expected_failed_ids=[],
    )
    with pytest.raises(ValueError, match="unseen source fragment"):
        validate_fact(claim, execution_messages)


def test_unknown_usage_aborts_causal_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execution_messages: list[dict]
) -> None:
    async def incomplete(config, directory, request):
        return "{}", {"usage_complete": False}

    monkeypatch.setattr("gemma4_agent.trajectories.factual_stage.structured_call", incomplete)
    with pytest.raises(ValueError, match="incomplete provider usage"):
        asyncio.run(
            review_facts(
                CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
                "issue",
                execution_messages,
                "policy",
                tmp_path / "facts",
                granularity="message",
            )
        )


def test_message_review_covers_each_response_and_pins_all_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execution_messages: list[dict]
) -> None:
    requests = []

    async def call(config, directory, request):
        directory.mkdir(parents=True, exist_ok=True)
        requests.append(json.loads(request[1]["content"]))
        return json.dumps(
            {"claims": [], "extraction_notes": "No probeable facts in this transport fixture."}
        ), {"usage_complete": True}

    monkeypatch.setattr("gemma4_agent.trajectories.factual_stage.structured_call", call)
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    directory = tmp_path / "facts"
    asyncio.run(
        review_facts(
            config, "issue", execution_messages, "policy", directory, granularity="message"
        )
    )
    assert factual_scopes(execution_messages, "message") == [2, 4]
    assert [len(row["public_trajectory"]) for row in requests] == [3, 5]
    assert all(
        len({a["message_index"] for a in row["indexed_assertions"]}) == 1 for row in requests
    )
    (directory / "scopes.json").write_text(
        json.dumps({"granularity": "message", "message_indices": [4]})
    )
    with pytest.raises(ValueError, match="omitted, reordered"):
        audit_facts(config, "issue", execution_messages, "policy", directory, granularity="message")
