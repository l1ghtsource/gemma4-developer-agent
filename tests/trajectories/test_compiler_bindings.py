import json

import pytest

from gemma4_agent.trajectories.argument_facts import asserted_argument_members
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import factual_request
from gemma4_agent.trajectories.language_facts import (
    LiteralContradiction,
    comparison_candidates,
    quoted_comparison,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("claimed", ["arg0", "arg1"])
def test_wire_preserves_original_ast_member_instead_of_the_observed_answer(
    alias: bool, claimed: str
) -> None:
    source = "def fun(self, arg0, /, arg1):\n    self_arg = node.args.args[0].arg"
    quote = f"{'self_arg' if alias else 'node.args.args[0].arg'} would be `{claimed}`."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect source."},
        {"role": "tool", "name": "read_file", "content": json.dumps({"content": source})},
        {"role": "assistant", "content": quote},
    ]
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    config.structured_output = "json_schema"
    schema = stage_response_format(
        config, factual_request("issue", rows, "policy", message_index=3)
    )["json_schema"]["schema"]
    fields = [
        v["properties"]
        for v in schema["properties"]["claims"]["items"]["anyOf"]
        if v["properties"]["kind"]["const"] == "python_signature"
    ]
    assert len(fields) == 1
    assert fields[0]["expected_regular"]["prefixItems"][0]["const"] == claimed
    assert fields[0]["source_quote"]["const"] == "def fun(self, arg0, /, arg1):"
    assert fields[0]["expected_regular"]["minItems"] == 1


def test_alias_binding_cannot_inherit_a_proposed_assignment() -> None:
    quote = "self_arg would be `arg0`."
    proposal = {"role": "assistant", "content": "self_arg = node.args.args[0].arg"}
    assert asserted_argument_members(quote, [proposal]) == []
    observed = {"role": "tool", "content": json.dumps({"content": proposal["content"]})}
    assert asserted_argument_members(quote, [observed]) == [("args", 0, "arg0")]


@pytest.mark.parametrize(
    "text",
    [
        "The literal 0 == 0 False.",
        "The literal 0 == 0 -> False.",
        "The literal 0 == 0 should be False.",
    ],
)
def test_truth_marker_is_never_executable_comparison_metadata(text: str) -> None:
    assert comparison_candidates(text) == ["0 == 0"]
    with pytest.raises(LiteralContradiction):
        quoted_comparison(comparison_candidates(text)[0], text)
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect literal semantics."},
        {"role": "assistant", "content": text},
    ]
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, factual_request("issue", rows, "policy"))["json_schema"][
        "schema"
    ]
    fields = [
        v["properties"]
        for v in schema["properties"]["claims"]["items"]["anyOf"]
        if v["properties"]["kind"]["const"] == "python_expression"
    ]
    assert fields
    assert all(v["source_quote"]["enum"] == ["0 == 0"] for v in fields)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python's `0 == 0.0` is True.", ["0 == 0.0"]),
        ("The chain 2 < 3 < 4 is True.", ["2 < 3 < 4"]),
        ("The conversion int(0.5) == 0 is True.", ["int(0.5) == 0"]),
        ("The comparison 0 == 0.0.", ["0 == 0.0"]),
        ("The comparison 1 + 0 == 0 is True.", []),
        ("The comparison 0 == 0 + 1 is True.", []),
        ("The comparison 0 == unknown is True.", []),
    ],
)
def test_comparison_binding_keeps_complete_original_operands_and_declared_scope(
    text: str, expected: list[str]
) -> None:
    assert comparison_candidates(text) == expected
