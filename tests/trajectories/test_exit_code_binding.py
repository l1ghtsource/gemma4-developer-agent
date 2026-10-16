import json

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualInventory,
    FactualRejection,
    asserted_exit_codes,
    factual_request,
    indexed_assertions,
    inventory_observations,
    possible_probe_kinds,
    validate_fact,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def exit_config() -> CollectionConfig:
    return CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )


def exit_messages(text: str, observed: int) -> list[dict]:
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect the actual command status."},
        {
            "role": "tool",
            "name": "run_command",
            "content": json.dumps({"stdout": "", "stderr": "", "exit_code": observed}),
        },
        {"role": "assistant", "content": text},
    ]


def exit_claim(rows: list[dict], claimed: int) -> FactualClaim:
    return FactualClaim(
        message_index=3,
        claim_source_id=indexed_assertions(rows)[0]["source_id"],
        evidence_indices=[2],
        kind="tool_exit",
        source_quote="",
        function_name="",
        expected_posonly=[],
        expected_regular=[],
        expected_kwonly=[],
        expected_exit_code=claimed,
        expected_test_counts={},
        expected_failed_ids=[],
    )


@pytest.mark.parametrize(
    "wording",
    [
        "The command reported exit code {value}.",
        "The command reported exit_status={value}.",
        "The command reported returncode: {value}.",
        "The command exited with code {value}.",
        "The command exited with status {value}.",
        "The command EXITED WITH CODE {value}.\r\n",
    ],
)
@pytest.mark.parametrize("claimed", [0, -9])
@pytest.mark.parametrize("matches", [True, False])
def test_exit_wording_binds_claimed_value_in_wire_and_actual_result(
    exit_config: CollectionConfig, wording: str, claimed: int, matches: bool
) -> None:
    observed = claimed if matches else 123
    rows = exit_messages(wording.format(value=claimed), observed)
    original = json.dumps(rows)
    assert possible_probe_kinds(rows) == ["tool_exit"]
    assert asserted_exit_codes(rows[3]["content"]) == [claimed]
    schema = stage_response_format(
        exit_config, factual_request("issue", rows, "policy", message_index=3)
    )["json_schema"]["schema"]
    variants = schema["properties"]["claims"]["items"]["anyOf"]
    fields = [
        variant["properties"]["expected_exit_code"]
        for variant in variants
        if variant["properties"]["kind"]["const"] == "tool_exit"
    ]
    assert fields
    assert all(field["enum"] == [claimed] for field in fields)
    compiled = exit_claim(rows, claimed)
    before = compiled.model_dump()
    if matches:
        assert validate_fact(compiled, rows) == {"exit_code": claimed}
    else:
        with pytest.raises(FactualRejection, match="contradicts actual command"):
            validate_fact(compiled, rows)
        with pytest.raises(ValueError, match="differs from the actual claim"):
            validate_fact(compiled.model_copy(update={"expected_exit_code": observed}), rows)
    assert compiled.model_dump() == before
    assert json.dumps(rows) == original


@pytest.mark.parametrize(
    "prefix", ["The command exited with code", "The command reported exit code"]
)
@pytest.mark.parametrize("value", ["0.6", "-1.5", "1e2", "0x10", "1_000", "2unknown"])
def test_exit_metadata_never_truncates_noninteger_suffixes(
    prefix: str, value: str, exit_config: CollectionConfig
) -> None:
    rows = exit_messages(f"{prefix} {value}.", 0)
    assert asserted_exit_codes(rows[3]["content"]) == []
    assert possible_probe_kinds(rows) == []
    schema = stage_response_format(
        exit_config, factual_request("issue", rows, "policy", message_index=3)
    )["json_schema"]["schema"]
    assert schema["properties"]["claims"]["maxItems"] == 0
    with pytest.raises(ValueError, match="explicit numeric exit-code"):
        validate_fact(exit_claim(rows, 0), rows)


def test_exit_kind_availability_does_not_override_an_explicit_refusal() -> None:
    rows = exit_messages("The pipeline command exited with code 1.", 0)
    assert indexed_assertions(rows)[0]["eligible_kinds"] == ["tool_exit"]
    with pytest.raises(FactualRejection, match="unsupported factual claims"):
        inventory_observations(
            FactualInventory(
                claims=[],
                unsupported_claim_ids=[indexed_assertions(rows)[0]["source_id"]],
                extraction_notes="The actual exit status disagrees with this original assertion.",
            ),
            rows,
            message_index=3,
        )


def test_multiple_exit_values_cannot_be_silently_reduced_to_the_observed_value() -> None:
    rows = exit_messages("The command reported exit code 0 or exited with code 1.", 0)
    assert asserted_exit_codes(rows[3]["content"]) == [0, 1]
    with pytest.raises(ValueError, match="differs from the actual claim"):
        validate_fact(exit_claim(rows, 0), rows)
