import json

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualInventory,
    PublicFactQuote,
    SupportedPublicFact,
    factual_request,
    indexed_assertions,
    indexed_public_evidence,
    inventory_observations,
    possible_probe_kinds,
    public_strings,
    selected_fact_quote,
    validate_fact,
    validate_supported_fact,
)
from gemma4_agent.trajectories.structured import stage_response_format


def claim(**kwargs: object) -> FactualClaim:
    return FactualClaim.model_validate(
        {
            "message_index": 2,
            "claim_quote": "The regular argument is arg1.",
            "evidence_indices": [1],
            "kind": "python_signature",
            "source_quote": "def fun(self, arg0, /, arg1):",
            "function_name": "fun",
            "expected_posonly": ["self", "arg0"],
            "expected_regular": ["arg1"],
            "expected_kwonly": [],
            "expected_exit_code": None,
            "expected_test_counts": {},
            "expected_failed_ids": [],
            **kwargs,
        }
    )


def messages(text: str = "The regular argument is arg1.") -> list[dict]:
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Issue: def fun(self, arg0, /, arg1):"},
        {"role": "assistant", "content": text},
    ]


def test_indexed_assertions_bind_original_bytes_without_retyping() -> None:
    rows = messages('The regular argument is arg1.\nKeep "5" and `attr` unchanged.')
    source = indexed_assertions(rows)[0]
    compiled = claim(claim_quote="", claim_source_id=source["source_id"])
    before = compiled.model_dump()
    assert validate_fact(compiled, rows)["regular"] == ["arg1"]
    assert compiled.model_dump() == before
    assert rows[2]["content"] == 'The regular argument is arg1.\nKeep "5" and `attr` unchanged.'
    with pytest.raises(ValueError, match="retyped"):
        validate_fact(compiled.model_copy(update={"claim_quote": "The argument is arg1."}), rows)
    with pytest.raises(ValueError, match=r"exact actual|different index"):
        validate_fact(compiled.model_copy(update={"message_index": 1}), rows)


def test_indexed_unsupported_selection_cannot_invent_a_student_claim() -> None:
    rows = messages("A falsely asserted observation happened.")
    source = indexed_assertions(rows)[0]
    with pytest.raises(ValueError, match="A falsely asserted observation"):
        inventory_observations(
            FactualInventory(
                claims=[], unsupported_claim_ids=[source["source_id"]], extraction_notes=""
            ),
            rows,
        )
    with pytest.raises(ValueError, match="outside the actual"):
        inventory_observations(
            FactualInventory(claims=[], unsupported_claim_ids=["invented-id"], extraction_notes=""),
            rows,
        )


@pytest.mark.parametrize("correct", [True, False])
def test_literal_language_probe_binds_exact_asserted_expression(correct: bool) -> None:
    expression = "int(0.6) == " + ("0" if correct else "1")
    rows = messages(f"The conversion satisfies `{expression}`.")
    compiled = claim(
        kind="python_expression",
        claim_quote="",
        claim_source_id=indexed_assertions(rows)[0]["source_id"],
        source_quote=expression,
    )
    if correct:
        assert validate_fact(compiled, rows)["expression"] == expression
    else:
        with pytest.raises(ValueError, match="comparison is false"):
            validate_fact(compiled, rows)
        with pytest.raises(ValueError, match="absent from the actual claim"):
            validate_fact(compiled.model_copy(update={"source_quote": "int(0.6) == 0"}), rows)


def test_explicit_false_literal_statement_is_bound_to_its_actual_words() -> None:
    rows = messages("The comparison `0.6 == 0` is False.")
    compiled = claim(
        kind="python_expression",
        claim_source_id=indexed_assertions(rows)[0]["source_id"],
        claim_quote="",
        source_quote="0.6 == 0",
    )
    assert validate_fact(compiled, rows)["value"] is False


def test_descriptive_test_counts_cannot_be_silently_corrected() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"stdout": "78 passed in 0.1s", "exit_code": 0})},
        {"role": "assistant", "content": "All 79 ext tests pass."},
    ]
    compiled = claim(
        kind="pytest_summary",
        claim_quote="",
        claim_source_id=indexed_assertions(rows)[0]["source_id"],
        expected_test_counts={"passed": 79},
    )
    with pytest.raises(ValueError, match="summary contradicts"):
        validate_fact(compiled, rows)
    with pytest.raises(ValueError, match="counts differ"):
        validate_fact(compiled.model_copy(update={"expected_test_counts": {"passed": 78}}), rows)


def test_actual_ast_checks_reasoning_instead_of_solution() -> None:
    assert validate_fact(claim(), messages())["regular"] == ["arg1"]
    wrong = claim(
        expected_regular=["arg0", "arg1"], claim_quote="The regular argument includes arg0."
    )
    with pytest.raises(ValueError, match="AST contradicts"):
        validate_fact(wrong, messages(wrong.claim_quote))


def test_escaped_factual_metadata_binds_real_values_without_changing_claim() -> None:
    header = "def fun(self, arg0, /, arg1):\n    pass"
    text = "The regular argument is arg1.\nThe positional-only group ends before it."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"content": header})},
        {"role": "assistant", "content": text},
    ]
    compiled = claim(claim_quote=json.dumps(text)[1:-1], source_quote=json.dumps(header)[1:-1])
    raw = compiled.model_dump()
    assert validate_fact(compiled, rows)["regular"] == ["arg1"]
    assert compiled.model_dump() == raw
    assert public_strings(rows[1]) == [header, rows[1]["content"]]
    assert public_strings(rows[1], include_result=False) == [header]
    wrong = compiled.model_copy(update={"expected_regular": ["arg0", "arg1"]})
    with pytest.raises(ValueError, match="AST contradicts"):
        validate_fact(wrong, rows)


def test_escaped_metadata_does_not_allow_paraphrased_or_future_source() -> None:
    rows = messages()
    rows.append({"role": "tool", "content": "def unseen(a):\n    pass"})
    with pytest.raises(ValueError, match="unseen"):
        validate_fact(claim(source_quote="def unseen(a):\\n    pass"), rows)
    with pytest.raises(ValueError, match="exact actual"):
        validate_fact(claim(claim_quote="The argument is arg1."), rows)


def supported(quote: str, evidence_quote: str, **kwargs: object) -> SupportedPublicFact:
    return SupportedPublicFact.model_validate(
        {
            "message_index": 2,
            "claim_quote": quote,
            "evidence": [{"message_index": 1, "quote": evidence_quote}],
            "derivation": "The earlier actual output supports this limited statement.",
            **kwargs,
        }
    )


def test_nonprobeable_base_fix_fact_has_exact_separate_coverage() -> None:
    text = "The reproducer fails on base and passes after the patch."
    rows = [
        {"role": "system", "content": "Public policy"},
        {
            "role": "tool",
            "content": json.dumps(
                {
                    "stdout": "base exit: 1\nall ok\n",
                    "stderr": "AssertionError: handler should be gone",
                }
            ),
        },
        {"role": "assistant", "content": text},
    ]
    fact = supported(text, "base exit: 1\nall ok")
    inventory = FactualInventory(
        claims=[],
        unsupported_factual_quotes=[],
        supported_nonprobeable=[fact],
        extraction_notes="Supported outside the declared executable mechanisms.",
    )
    result = inventory_observations(inventory, rows)
    assert result["observations"] == []
    assert result["supported_nonprobeable"] == [fact.model_dump()]
    assert rows[2]["content"] == text
    rows[1]["content"] = json.dumps({"stdout": "all ok\n"})
    with pytest.raises(ValueError, match="invented evidence"):
        inventory_observations(inventory, rows)


@pytest.mark.parametrize(
    "text",
    [
        "The command reported exit code 0.",
        "The suite had 319 passed tests.",
        "node.args.args[0] is `arg0`.",
        "self_arg would be `arg0`.",
        "The same four failures remain.",
        "The check reported KeyError: 'italic'.",
    ],
)
def test_nonprobeable_category_cannot_bypass_known_executable_claims(text: str) -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": "actual evidence"},
        {"role": "assistant", "content": text},
    ]
    with pytest.raises(ValueError, match="cannot bypass"):
        validate_supported_fact(supported(text, "actual evidence"), rows)


@pytest.mark.parametrize("evidence_index", [2, 3])
def test_supported_fact_never_uses_future_or_assistant_as_proof(evidence_index: int) -> None:
    text = "The API check succeeded."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "original issue"},
        {"role": "assistant", "content": text},
        {"role": "tool", "content": "all ok"},
    ]
    fact = supported(
        text, "all ok", evidence=[{"message_index": evidence_index, "quote": "all ok"}]
    )
    with pytest.raises(ValueError, match="future or assistant"):
        validate_supported_fact(fact, rows)


def test_nonprobeable_fact_cannot_hide_a_prior_literal_ast_alias() -> None:
    text = "first_parameter is `arg0`."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": "first_parameter = node.args.args[0].arg"},
        {"role": "assistant", "content": text},
    ]
    with pytest.raises(ValueError, match="cannot bypass"):
        validate_supported_fact(supported(text, rows[1]["content"]), rows)


@pytest.mark.parametrize(
    "text",
    [
        "The fix combines node.args.posonlyargs + node.args.args.",
        "The cause read self_arg from node.args.args[0].arg only.",
        "The function wraps a bound-method argument in WeakMethod(handler).",
    ],
)
def test_source_descriptions_do_not_invent_concrete_signature_values(text: str) -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": "visible source and actual patch"},
        {"role": "assistant", "content": text},
    ]
    validate_supported_fact(supported(text, rows[1]["content"]), rows)
    assert "python_signature" not in indexed_assertions(rows)[0]["eligible_kinds"]


def test_mixed_assertion_keeps_its_executable_count_check_and_semantic_evidence() -> None:
    text = "The behavior check works and all 84 tests passed."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"stdout": "ok\n84 passed in 0.1s"})},
        {"role": "assistant", "content": text},
    ]
    compiled = claim(kind="pytest_summary", claim_quote=text, expected_test_counts={"passed": 84})
    inventory = FactualInventory(
        claims=[compiled],
        supported_nonprobeable=[supported(text, "ok")],
        extraction_notes="Numeric clause and public check are separately grounded.",
    )
    assert inventory_observations(inventory, rows)["observations"] == [{"passed": 84}]
    inventory.claims = []
    with pytest.raises(ValueError, match="cannot bypass"):
        inventory_observations(inventory, rows)
    inventory.claims = [compiled]
    rows[1]["content"] = json.dumps({"stdout": "ok\n83 passed in 0.1s"})
    with pytest.raises(ValueError, match="summary contradicts"):
        inventory_observations(inventory, rows)


def test_indexed_evidence_copies_actual_quotes_and_line_endings_without_retyping() -> None:
    text = 'if ready:\r\n    return "value"\r\n'
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"content": text})},
    ]
    source = indexed_public_evidence(rows)[1]
    assert source["source_id"] == "m1-s0"
    proof = PublicFactQuote(
        message_index=1, source_id=source["source_id"], first_line=1, last_line=2
    )
    assert selected_fact_quote(proof, rows) == text
    assert source["lines"][1]["text"] == '    return "value"'


@pytest.mark.parametrize(
    "change",
    [
        {"message_index": 0},
        {"last_line": 3},
        {"quote": "model-added wording"},
        {"source_id": "missing"},
    ],
)
def test_indexed_evidence_rejects_changed_source_range_or_retyped_text(change: dict) -> None:
    rows = [{"role": "system", "content": "policy"}, {"role": "tool", "content": "one\ntwo\n"}]
    proof = PublicFactQuote.model_validate(
        {"message_index": 1, "source_id": "m1-s0", "first_line": 1, "last_line": 2, **change}
    )
    with pytest.raises(ValueError, match=r"unavailable|retyped"):
        selected_fact_quote(proof, rows)


def test_factual_claim_cannot_use_an_unrelated_count_to_validate_a_base_fix_statement() -> None:
    text = "Fails on base, passes after the patch."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"stdout": "1 passed in 0.1s"})},
        {"role": "assistant", "content": text},
    ]
    compiled = claim(kind="pytest_summary", claim_quote=text, expected_test_counts={"passed": 1})
    with pytest.raises(ValueError, match="does not state"):
        validate_fact(compiled, rows)


def test_factual_wire_pairs_count_kind_with_only_the_actual_count_fragment() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"stdout": "base exit: 1\n21 passed in 0.1s"})},
        {"role": "assistant", "content": "Fails on base, passes after the patch. 21 passed tests."},
    ]
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    schema = stage_response_format(config, factual_request("issue", rows, "policy"))["json_schema"][
        "schema"
    ]
    variants = schema["properties"]["claims"]["items"]["anyOf"]
    counts = [v for v in variants if v["properties"]["kind"]["const"] == "pytest_summary"]
    source_id = counts[0]["properties"]["claim_source_id"]["const"]
    source = next(s for s in indexed_assertions(rows) if s["source_id"] == source_id)
    assert source["text"] == "21 passed tests."
    assert counts[0]["properties"]["claim_quote"]["maxLength"] == 0
    assert counts[0]["properties"]["expected_test_counts"]["minProperties"] == 1
    for proof in schema["$defs"]["PublicFactQuote"]["anyOf"]:
        assert proof["properties"]["quote"]["maxLength"] == 0
        assert "source_id" in proof["required"]
        assert "const" in proof["properties"]["message_index"]
        assert proof["properties"]["last_line"]["maximum"] >= 1


@pytest.mark.parametrize(
    "change",
    [
        {"evidence_indices": [2]},
        {"source_quote": "def unseen(a):"},
        {"claim_quote": "Invented rationale quote."},
    ],
)
def test_factual_compiler_cannot_invent_prefix_evidence(change: dict) -> None:
    with pytest.raises(ValueError, match=r"unavailable|unseen|exact"):
        validate_fact(claim(**change), messages())


def test_truncated_failures_cannot_prove_identical_runs() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {
            "role": "tool",
            "content": json.dumps({"stdout": "FAILED t.py::one - error\n4 failed in 1.0s"}),
        },
        {
            "role": "tool",
            "content": json.dumps({"stdout": "FAILED t.py::two - error\n4 failed in 1.0s"}),
        },
        {"role": "assistant", "content": "The same four failures remain."},
    ]
    check = claim(
        kind="same_failed_ids",
        message_index=3,
        claim_quote=rows[3]["content"],
        evidence_indices=[1, 2],
        expected_failed_ids=["t.py::one"],
    )
    with pytest.raises(ValueError, match="Identical failures"):
        validate_fact(check, rows)


def test_matching_truncated_tails_cannot_prove_all_failure_identities() -> None:
    result = {"stdout": "FAILED t.py::one - error\n4 failed in 1.0s"}
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps(result)},
        {"role": "tool", "content": json.dumps(result)},
        {"role": "assistant", "content": "The same four failures remain."},
    ]
    check = claim(
        kind="same_failed_ids",
        message_index=3,
        claim_quote=rows[3]["content"],
        evidence_indices=[1, 2],
        expected_failed_ids=["t.py::one"],
    )
    with pytest.raises(ValueError, match="Incomplete failure identities"):
        validate_fact(check, rows)


def test_test_counts_require_real_complete_summary() -> None:
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "content": json.dumps({"stdout": "319 passed in 1.0s"})},
        {"role": "assistant", "content": "All 319 tests passed."},
    ]
    check = claim(
        kind="pytest_summary", claim_quote=rows[2]["content"], expected_test_counts={"passed": 319}
    )
    assert validate_fact(check, rows) == {"passed": 319}
    rows[1]["content"] = json.dumps({"stdout": "OK\n[output truncated]"})
    with pytest.raises(ValueError, match="cannot support"):
        validate_fact(check, rows)


@pytest.mark.parametrize("kind", ["tool_exit", "pytest_summary", "same_failed_ids"])
def test_factual_compiler_cannot_silently_repair_an_incorrect_claim(kind: str) -> None:
    if kind == "tool_exit":
        text = "The command completed with exit code 0."
        evidence = [{"exit_code": 1}]
        fields = {"expected_exit_code": 1}
    elif kind == "pytest_summary":
        text = "The selected pytest run reported 319 passed tests."
        evidence = [{"stdout": "3 passed, 1 failed in 1.00s"}]
        fields = {"expected_test_counts": {"passed": 3, "failed": 1}}
    else:
        text = "Both runs have the same failed test: test_api.py::test_b."
        result = {"stdout": "FAILED test_api.py::test_a - AssertionError\n1 failed in 1.00s"}
        evidence = [result, result]
        fields = {"expected_failed_ids": ["test_api.py::test_a"]}
    rows = [
        {"role": "system", "content": "policy"},
        *({"role": "tool", "content": json.dumps(value)} for value in evidence),
        {"role": "assistant", "content": text},
    ]
    compiled = claim(
        kind=kind,
        message_index=len(rows) - 1,
        claim_quote=text,
        evidence_indices=list(range(1, len(rows) - 1)),
        **fields,
    )
    with pytest.raises(ValueError, match="actual claim quote"):
        validate_fact(compiled, rows)


def test_factual_schema_limits_indices_to_actual_message_roles() -> None:
    rows = messages()
    rows.insert(2, {"role": "tool", "content": "actual preceding observation"})
    request = factual_request("original issue", rows, "policy")
    numbered = json.loads(request[-1]["content"])["public_trajectory"]
    assert [row["message_index"] for row in numbered] == list(range(4))
    assert [{k: v for k, v in row.items() if k != "message_index"} for row in numbered] == rows
    config = CollectionConfig(
        docker_host="unix:///tmp/fixture.sock",
        gemma_tokenizer="fixture",
        structured_output="json_schema",
    )
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    properties = schema["$defs"]["FactualClaim"]["properties"]
    assert properties["message_index"]["enum"] == [3]
    assert properties["evidence_indices"]["items"]["enum"] == [1, 2]


@pytest.mark.parametrize("kind", ["tool_exit", "tool_exception", "pytest_summary"])
def test_actual_sdk_command_error_keeps_nested_execution_evidence(kind: str) -> None:
    result = {
        "status": "error",
        "error_type": "CommandError",
        "details": {
            "exit_code": 1,
            "stderr": "Traceback (most recent call last):\nKeyError: 'italic'\n",
            "stdout": "1 failed in 0.10s\n",
        },
    }
    text = "The command reported exit code 1 and KeyError: 'italic'; pytest reports 1 failed."
    rows = [
        {"role": "system", "content": "policy"},
        {"role": "tool", "name": "run_command", "content": json.dumps(result)},
        {"role": "assistant", "content": text},
    ]
    compiled = claim(
        kind=kind,
        claim_quote=text,
        source_quote="KeyError: 'italic'",
        expected_exit_code=1,
        expected_test_counts={"failed": 1},
    )
    assert validate_fact(compiled, rows)


def test_observed_exception_does_not_invent_a_pipeline_exit_code() -> None:
    text = "On base it fails with KeyError: 'italic'."
    rows = [
        {"role": "system", "content": "policy"},
        {
            "role": "tool",
            "content": json.dumps({"exit_code": 0, "stdout": "KeyError: 'italic'\n"}),
        },
        {"role": "assistant", "content": text},
    ]
    check = claim(kind="tool_exception", claim_quote=text, source_quote="KeyError: 'italic'")
    assert validate_fact(check, rows)["observed_exception"] == "KeyError: 'italic'"
    with pytest.raises(ValueError, match="explicit numeric"):
        validate_fact(check.model_copy(update={"kind": "tool_exit", "expected_exit_code": 1}), rows)
    rows[1]["content"] = json.dumps({"exit_code": 0, "stdout": "all OK\n"})
    with pytest.raises(ValueError, match="exception is absent"):
        validate_fact(check, rows)


@pytest.mark.parametrize(
    "text",
    [
        "`node.args.args[0]` is actually `arg0`.",
        "self_arg would be `arg0` instead of `self`.",
    ],
)
def test_compiler_cannot_repair_literal_ast_access_or_source_alias(text: str) -> None:
    rows = messages(text)
    rows.insert(
        2,
        {
            "role": "tool",
            "content": json.dumps({"content": "self_arg = node.args.args[0].arg"}),
        },
    )
    compiled = claim(message_index=3, claim_quote=text, evidence_indices=[1, 2])
    with pytest.raises(ValueError, match="actual claim quote"):
        validate_fact(compiled, rows)
    correctly_compiled = compiled.model_copy(update={"expected_regular": ["arg0"]})
    with pytest.raises(ValueError, match="AST contradicts"):
        validate_fact(correctly_compiled, rows)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The observed output says all OK.", []),
        ("The command reported exit code 1.", ["tool_exit"]),
        ("It raised KeyError: 'italic'.", ["tool_exception"]),
        ("The same four failures remain.", ["same_failed_ids"]),
        ("319 tests passed.", ["pytest_summary"]),
        ("The full existing suite (84 tests) passes.", ["pytest_summary"]),
        ("All 79 ext tests pass.", ["pytest_summary"]),
    ],
)
def test_compiler_schema_does_not_infer_exit_codes_or_counts_from_other_facts(
    text: str, expected: list[str]
) -> None:
    rows = messages(text)
    assert possible_probe_kinds(rows) == expected
    config = CollectionConfig(
        docker_host="unix:///tmp/fixture.sock",
        gemma_tokenizer="fixture",
        structured_output="json_schema",
    )
    schema = stage_response_format(config, factual_request("issue", rows, "policy"))["json_schema"][
        "schema"
    ]
    if expected:
        assert schema["$defs"]["FactualClaim"]["properties"]["kind"]["enum"] == expected
    else:
        assert schema["properties"]["claims"]["maxItems"] == 0
        assert "unsupported_claim_ids" in schema["required"]
