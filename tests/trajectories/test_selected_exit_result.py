import copy
import json

import pytest
from jsonschema import Draft202012Validator

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualRejection,
    factual_request,
    validate_fact,
)
from gemma4_agent.trajectories.factual_compilation import complete_compilation_request
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def command_rows() -> list[dict]:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect a pipeline."},
    ]
    for identifier, command, code in [
        ("other", "false", 1),
        ("pipeline", "python repro.py | tail -4", 0),
    ]:
        rows.append(
            {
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
        )
        rows.append(
            {
                "role": "tool",
                "name": "run_command",
                "tool_call_id": identifier,
                "content": json.dumps(
                    {
                        "status": "ok",
                        "stdout": "printed exit_code=1 and traceback",
                        "stderr": "",
                        "exit_code": code,
                    }
                ),
            }
        )
    rows.append({"role": "assistant", "content": "The pipeline command exited with code 1."})
    return rows


def selected_claim(rows: list[dict], expected: int = 1) -> FactualClaim:
    return FactualClaim(
        message_index=6,
        claim_source_id="a6-content-0",
        evidence_indices=[1, 3, 5],
        kind="tool_exit",
        source_quote=rows[6]["content"],
        source_message_index=5,
        execution_source_id="m5-command",
        function_name="",
        expected_posonly=[],
        expected_regular=[],
        expected_kwonly=[],
        expected_exit_code=expected,
        expected_test_counts={},
        expected_failed_ids=[],
    )


def test_wrong_pipeline_exit_is_wire_valid_but_selected_status_refuses(
    command_rows: list[dict],
) -> None:
    config = CollectionConfig.model_construct(structured_output="json_schema")
    request = complete_compilation_request(
        config, factual_request("issue", command_rows, "policy", message_index=6)
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    claim = selected_claim(command_rows)
    value = {
        "compiled_assertions": [
            {
                "claim_source_id": "a6-content-0",
                "disposition": "probe",
                "claims": [claim.model_dump()],
                "fact": None,
            }
        ],
        "extraction_notes": "Original asserted1 is preserved against selected observed0.",
    }
    Draft202012Validator(schema).validate(value)
    before = copy.deepcopy(command_rows)
    with pytest.raises(FactualRejection, match="selected command result"):
        validate_fact(claim, command_rows)
    with pytest.raises(ValueError, match="original asserted integer"):
        validate_fact(claim.model_copy(update={"expected_exit_code": 0}), command_rows)
    assert command_rows == before


def test_other_context_and_printed_status_do_not_change_selected_actual_status(
    command_rows: list[dict],
) -> None:
    command_rows[6]["content"] = "The pipeline command exited with code 0."
    claim = selected_claim(command_rows, 0)
    observed = validate_fact(claim, command_rows)
    assert observed["exit_code"] == 0
    assert observed["execution_source_id"] == "m5-command"
    assert observed["tool_call_id"] == "pipeline"
    assert "not a pipeline component status" in observed["scope"]


@pytest.mark.parametrize(
    "mutation", ["index", "future", "duplicate", "refused", "unmatched", "quote"]
)
def test_selected_result_requires_one_completed_matching_pair(
    command_rows: list[dict], mutation: str
) -> None:
    claim = selected_claim(command_rows)
    if mutation == "index":
        claim.source_message_index = 3
    elif mutation == "future":
        claim.execution_source_id = "m7-command"
    elif mutation == "duplicate":
        command_rows.insert(6, copy.deepcopy(command_rows[5]))
        claim.message_index = 7
        claim.claim_source_id = "a7-content-0"
    elif mutation == "refused":
        command_rows[5]["content"] = json.dumps(
            {
                "status": "error",
                "error_type": "PermissionDenied",
                "stdout": "",
                "stderr": "",
                "exit_code": 0,
            }
        )
    elif mutation == "unmatched":
        command_rows[5]["tool_call_id"] = "absent"
    else:
        claim.source_quote = "The pipeline command exited with code 0."
    with pytest.raises(ValueError, match=r"paired|original asserted integer"):
        validate_fact(claim, command_rows)


def test_binding_is_not_a_semantic_command_referent_or_revision_oracle(
    command_rows: list[dict],
) -> None:
    # A deliberately wrong selected referent passes numeric consistency; semantic reviews remain mandatory.
    claim = selected_claim(command_rows).model_copy(
        update={"execution_source_id": "m3-command", "source_message_index": 3}
    )
    result = validate_fact(claim, command_rows)
    assert result["exit_code"] == 1
    assert "semantic command referent or revision identity" in result["scope"]


def test_unpaired_flat_observation_keeps_only_the_legacy_status_profile() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect status."},
        {"role": "tool", "content": '{"stdout":"","stderr":"","exit_code":0}'},
        {"role": "assistant", "content": "The command exited with code 0."},
    ]
    config = CollectionConfig.model_construct(structured_output="json_schema")
    request = complete_compilation_request(
        config, factual_request("issue", rows, "policy", message_index=3)
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    probe = schema["properties"]["compiled_assertions"]["prefixItems"][0]["anyOf"]
    variants = [v for v in probe if v["properties"]["disposition"]["const"] == "probe"]
    assert variants
    assert all(
        v["properties"]["execution_source_id"]["const"] == ""
        for v in variants[0]["properties"]["claims"]["items"]["anyOf"]
    )


def test_malformed_or_refused_paired_results_do_not_get_a_flat_metadata_fallback(
    command_rows: list[dict],
) -> None:
    for index in [3, 5]:
        command_rows[index]["content"] = (
            '{"status":"error","error_type":"PermissionDenied","stdout":"","stderr":"refused","exit_code":0}'
        )
    config = CollectionConfig.model_construct(structured_output="json_schema")
    request = complete_compilation_request(
        config, factual_request("issue", command_rows, "policy", message_index=6)
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    variants = schema["properties"]["compiled_assertions"]["prefixItems"][0]["anyOf"]
    assert all(v["properties"]["disposition"]["const"] != "probe" for v in variants)
