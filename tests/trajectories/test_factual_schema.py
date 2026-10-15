import json

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualRejection,
    factual_request,
    validate_fact,
)
from gemma4_agent.trajectories.factual_schema import literal_python_headers
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.mark.parametrize("claimed", [0, 1, -9])
@pytest.mark.parametrize("observed", [0, 123])
def test_exit_wire_keeps_the_original_claimed_value_even_when_the_observation_disagrees(
    claimed: int, observed: int
) -> None:
    messages = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect command status."},
        {
            "role": "tool",
            "content": json.dumps({"stdout": "done", "stderr": "", "exit_code": observed}),
        },
        {"role": "assistant", "content": f"The command reported exit code {claimed}."},
    ]
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(
        config, factual_request("issue", messages, "policy", message_index=3)
    )["json_schema"]["schema"]
    fields = [
        v["properties"]["expected_exit_code"]
        for v in schema["properties"]["claims"]["items"]["anyOf"]
        if v["properties"]["kind"]["const"] == "tool_exit"
    ]
    assert fields
    assert all(f["enum"] == [claimed] for f in fields)


@pytest.mark.parametrize(
    "header",
    [
        "def fun(self, arg0, /, arg1):",
        "async def fun(arg: dict[str, int], *, other=':') -> str:",
        "def fun(\r\n    first, /,\r\n    second: str = ':',\r\n):",
    ],
)
def test_header_catalog_preserves_only_complete_actual_header_bytes(header):
    rows = [{"role": "tool", "content": json.dumps({"content": "```python\n" + header + "\n```"})}]
    result = literal_python_headers(rows)
    assert [r["source_quote"] for r in result] == [header]
    assert result[0]["function_name"] == "fun"


@pytest.mark.parametrize(
    "text", ["def missing(arg", "def bad(arg)\n", "self_arg = node.args.args[0].arg"]
)
def test_header_catalog_never_repairs_a_truncated_or_nonheader_fragment(text):
    assert literal_python_headers([{"role": "tool", "content": text}]) == []


def test_proposed_assistant_command_cannot_become_an_observed_header():
    rows = [
        {"role": "assistant", "content": "def unseen(arg):"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"arguments": "def fake(arg):"}}],
        },
    ]
    assert literal_python_headers(rows) == []


def test_signature_wire_selects_real_header_and_retains_wrong_claim_for_rejection():
    header = "def fun(self, arg0, /, arg1):"
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Check the source."},
        {
            "role": "tool",
            "name": "read_file",
            "content": json.dumps({"content": header + "\n    self_arg = node.args.args[0].arg"}),
        },
        {"role": "assistant", "content": "node.args.args[0] is `arg0`."},
    ]
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    wire = stage_response_format(config, factual_request("issue", rows, "policy", message_index=3))[
        "json_schema"
    ]["schema"]
    variants = [
        v["properties"]
        for v in wire["properties"]["claims"]["items"]["anyOf"]
        if v["properties"]["kind"]["const"] == "python_signature"
    ]
    assert len(variants) == 1
    fields = variants[0]
    assert fields["source_quote"]["const"] == header
    assert fields["source_message_index"]["const"] == 2
    assert fields["function_name"]["const"] == "fun"
    assert fields["evidence_indices"]["const"] == [1, 2]
    claim = FactualClaim(
        message_index=3,
        claim_quote=rows[3]["content"],
        evidence_indices=[1, 2],
        kind="python_signature",
        source_quote=header,
        source_message_index=2,
        function_name="fun",
        expected_posonly=[],
        expected_regular=["arg0"],
        expected_kwonly=[],
        expected_exit_code=None,
        expected_test_counts={},
        expected_failed_ids=[],
    )
    with pytest.raises(FactualRejection, match="AST contradicts"):
        validate_fact(claim, rows)
    claim.source_message_index = 1
    with pytest.raises(ValueError, match="unseen source"):
        validate_fact(claim, rows)
    claim.source_message_index = 3
    with pytest.raises(ValueError, match="outside the declared"):
        validate_fact(claim, rows)


def test_a_claim_naming_fun_cannot_borrow_a_matching_signature_from_another_function():
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "def fun(self, arg0, /, arg1):\ndef other(arg0):"},
        {
            "role": "assistant",
            "content": "For `def fun(self, arg0, /, arg1):`, node.args.args[0] is `arg0`.",
        },
    ]
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, factual_request("issue", rows, "policy"))["json_schema"][
        "schema"
    ]
    variants = schema["properties"]["claims"]["items"]["anyOf"]
    assert {v["properties"]["function_name"]["const"] for v in variants} == {"fun"}
    claim = FactualClaim(
        message_index=2,
        claim_quote=rows[2]["content"],
        evidence_indices=[1],
        kind="python_signature",
        source_quote="def other(arg0):",
        source_message_index=1,
        function_name="other",
        expected_posonly=[],
        expected_regular=["arg0"],
        expected_kwonly=[],
        expected_exit_code=None,
        expected_test_counts={},
        expected_failed_ids=[],
    )
    with pytest.raises(ValueError, match="function differs"):
        validate_fact(claim, rows)
