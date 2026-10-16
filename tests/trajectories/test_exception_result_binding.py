import json
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.execution_facts import (
    asserted_exception_quotes,
    completed_command_sources,
)
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualInventory,
    FactualRejection,
    factual_request,
    indexed_assertions,
    validate_fact,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def command_rows() -> list[dict]:
    def action(identifier: str, command: str) -> dict:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": identifier,
                    "type": "function",
                    "function": {
                        "name": "run_command",
                        "arguments": json.dumps({"command": command}),
                    },
                }
            ],
        }

    return [
        {"role": "system", "content": "Declared synthetic parser fixture; no command is executed."},
        {"role": "user", "content": "Inspect the source revision and reproducer."},
        action("call-1", "git rev-parse HEAD"),
        {
            "role": "tool",
            "name": "run_command",
            "tool_call_id": "call-1",
            "content": json.dumps(
                {"status": "ok", "stdout": "fixture-base\n", "stderr": "", "exit_code": 0}
            ),
        },
        action("call-2", "python repro.py"),
        {
            "role": "tool",
            "name": "run_command",
            "tool_call_id": "call-2",
            "content": json.dumps(
                {
                    "status": "error",
                    "error_type": "CommandError",
                    "details": {
                        "stdout": "",
                        "stderr": "Traceback\r\nKeyError: 'missing'\r\n",
                        "exit_code": 1,
                    },
                }
            ),
        },
        {
            "role": "assistant",
            "content": "At the supplied revision, the reproducer raised KeyError: 'missing'.",
        },
    ]


def exception_claim(rows: list[dict], asserted: str = "KeyError: 'missing'") -> FactualClaim:
    return FactualClaim(
        message_index=6,
        claim_source_id=indexed_assertions(rows)[0]["source_id"],
        evidence_indices=[1, 3, 5],
        kind="tool_exception",
        source_quote=asserted,
        source_message_index=5,
        execution_source_id="m5-command",
        function_name="",
        expected_posonly=[],
        expected_regular=[],
        expected_kwonly=[],
        expected_exit_code=None,
        expected_test_counts={},
        expected_failed_ids=[],
    )


def exception_schema(rows: list[dict]) -> dict:
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    return stage_response_format(
        config, factual_request("fixture", rows, "policy", message_index=6)
    )["json_schema"]["schema"]


def inventory(claim: FactualClaim) -> dict:
    return FactualInventory(
        claims=[claim], extraction_notes="Declared synthetic metadata."
    ).model_dump()


def test_bound_exception_selects_one_completed_result_without_proving_revision(command_rows):
    compiled = exception_claim(command_rows)
    before = deepcopy(command_rows), compiled.model_dump()
    schema = exception_schema(command_rows)
    Draft202012Validator(schema).validate(inventory(compiled))
    selected = validate_fact(compiled, command_rows)
    assert selected["observed_exception"] == "KeyError: 'missing'"
    assert selected["source_message_index"] == 5
    assert selected["execution_source_id"] == "m5-command"
    assert selected["tool_call_id"] == "call-2"
    assert "not shell failure, revision identity or every assertion clause" in selected["scope"]
    assert (command_rows, compiled.model_dump()) == before


@pytest.mark.parametrize("observed", ["KeyError: 'missing'", "TypeError: 'other'"])
def test_wrong_asserted_exception_remains_wire_valid_and_semantically_refused(
    command_rows, observed
):
    command_rows[6]["content"] = "The reproducer raised ValueError: 'missing'."
    result = json.loads(command_rows[5]["content"])
    result["details"]["stderr"] = observed
    command_rows[5]["content"] = json.dumps(result)
    compiled = exception_claim(command_rows, "ValueError: 'missing'")
    schema = exception_schema(command_rows)
    Draft202012Validator(schema).validate(inventory(compiled))
    with pytest.raises(FactualRejection, match="Asserted exception is absent"):
        validate_fact(compiled, command_rows)
    corrected = compiled.model_copy(update={"source_quote": observed})
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(inventory(corrected))
    with pytest.raises(ValueError, match="changed or truncated"):
        validate_fact(corrected, command_rows)


def test_matching_text_in_another_completed_result_cannot_rescue_the_selected_result(command_rows):
    command_rows[3]["content"] = json.dumps(
        {"status": "ok", "stdout": "KeyError: 'missing'", "stderr": "", "exit_code": 0}
    )
    command_rows[5]["content"] = json.dumps(
        {"status": "ok", "stdout": "no exception text", "stderr": "", "exit_code": 0}
    )
    with pytest.raises(FactualRejection, match="selected command output"):
        validate_fact(exception_claim(command_rows), command_rows)


@pytest.mark.parametrize("observed", ["SomeKeyError: 'missing'", "KeyError: 'missing-tail'"])
def test_observed_exception_type_and_quoted_message_are_complete_tokens(command_rows, observed):
    result = json.loads(command_rows[5]["content"])
    result["details"]["stderr"] = observed
    command_rows[5]["content"] = json.dumps(result)
    with pytest.raises(FactualRejection, match="Asserted exception is absent"):
        validate_fact(exception_claim(command_rows), command_rows)


@pytest.mark.parametrize(
    "change",
    [
        "missing_id",
        "wrong_id",
        "duplicate_call",
        "duplicate_result",
        "wrong_tool",
        "refused",
        "missing_details",
        "bool_exit",
        "string_exit",
        "missing_stderr",
        "invalid_json",
        "non_object",
        "conflicting_status",
    ],
)
def test_unpaired_refused_or_malformed_results_are_excluded_and_fail_technically(
    command_rows, change
):
    result = json.loads(command_rows[5]["content"])
    if change == "missing_id":
        command_rows[5].pop("tool_call_id")
    elif change == "wrong_id":
        command_rows[5]["tool_call_id"] = "unmatched"
    elif change == "duplicate_call":
        command_rows[2]["tool_calls"][0]["id"] = "call-2"
    elif change == "duplicate_result":
        command_rows[3]["tool_call_id"] = "call-2"
    elif change == "wrong_tool":
        command_rows[5]["name"] = "read_file"
    elif change == "refused":
        result = {
            "status": "error",
            "error_type": "WriteDenied",
            "stdout": "KeyError: 'missing'",
            "stderr": "",
            "exit_code": 1,
        }
    elif change == "missing_details":
        result.pop("details")
    elif change == "bool_exit":
        result["details"]["exit_code"] = True
    elif change == "string_exit":
        result["details"]["exit_code"] = "1"
    elif change == "missing_stderr":
        result["details"].pop("stderr")
    elif change == "non_object":
        result = []
    elif change == "conflicting_status":
        result = {
            "status": "ok",
            "error_type": "WriteDenied",
            "stdout": "KeyError: 'missing'",
            "stderr": "",
            "exit_code": 0,
        }
    command_rows[5]["content"] = "invalid json" if change == "invalid_json" else json.dumps(result)
    assert "m5-command" not in {s["source_id"] for s in completed_command_sources(command_rows[:6])}
    with pytest.raises(ValueError, match="uniquely paired earlier command result") as error:
        validate_fact(exception_claim(command_rows), command_rows)
    assert type(error.value) is ValueError
    with pytest.raises(ValidationError):
        Draft202012Validator(exception_schema(command_rows)).validate(
            inventory(exception_claim(command_rows))
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"source_message_index": 3},
        {"execution_source_id": "m3-command"},
        {"source_message_index": None},
        {"evidence_indices": [1, 3]},
        {"source_message_index": 6, "execution_source_id": "m6-command", "evidence_indices": [6]},
    ],
)
def test_result_identity_causality_and_evidence_membership_remain_mandatory(command_rows, updates):
    compiled = exception_claim(command_rows).model_copy(update=updates)
    with pytest.raises(
        ValueError, match=r"uniquely paired|outside the declared|unavailable, future"
    ) as error:
        validate_fact(compiled, command_rows)
    assert type(error.value) is ValueError
    with pytest.raises(ValidationError):
        Draft202012Validator(exception_schema(command_rows)).validate(inventory(compiled))


@pytest.mark.parametrize("quote", ["KeyError: 'miss'", "KeyError: '", "TypeError: 'missing'"])
def test_original_asserted_exception_cannot_be_truncated_or_replaced(command_rows, quote):
    compiled = exception_claim(command_rows, quote)
    with pytest.raises(ValueError, match="changed or truncated"):
        validate_fact(compiled, command_rows)
    with pytest.raises(ValidationError):
        Draft202012Validator(exception_schema(command_rows)).validate(inventory(compiled))


def test_legacy_metadata_keeps_its_original_multi_evidence_refusal(command_rows):
    compiled = exception_claim(command_rows).model_copy(update={"execution_source_id": ""})
    with pytest.raises(ValueError, match="real tool observations"):
        validate_fact(compiled, command_rows)


def test_result_binding_cannot_bypass_another_probe_kind(command_rows):
    compiled = exception_claim(command_rows).model_copy(update={"kind": "tool_exit"})
    with pytest.raises(ValueError, match="requires a named-exception probe"):
        validate_fact(compiled, command_rows)


def test_output_text_does_not_claim_exception_execution_or_shell_failure(command_rows):
    command_rows[4]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": "printf example"}
    )
    command_rows[5]["content"] = json.dumps(
        {"status": "ok", "stdout": "KeyError: 'missing'", "stderr": "", "exit_code": 0}
    )
    selected = validate_fact(exception_claim(command_rows), command_rows)
    assert "Selected visible output text only" in selected["scope"]
    assert "exit_code" not in selected


@pytest.mark.parametrize(
    "text", ["KeyError: 'missing'.", 'ValueError: "wrong message".', "KeyError: 'can\\'t'."]
)
def test_complete_quoted_exception_parser_preserves_original_bytes(text):
    assert asserted_exception_quotes(text) == [text[:-1]]


@pytest.mark.parametrize(
    "text",
    [
        "ValueError: unquoted message",
        "KeyError: 'truncated",
        "A quoted 'message' without an exception",
    ],
)
def test_unbounded_exception_text_never_enters_the_new_bound_path(text):
    assert asserted_exception_quotes(text) == []
