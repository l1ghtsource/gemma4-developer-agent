from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from gemma4_agent.trajectories.factual import (
    PublicFactQuote,
    indexed_public_evidence,
    selected_fact_quote,
)
from gemma4_agent.trajectories.factual_schema import bound_fact_evidence


def source(text: str, index: int = 1, kind: str = "observation") -> dict:
    return {
        "message_index": index,
        "source_id": f"m{index}-{'command' if kind == 'executed_argument' else 's0'}",
        "source_kind": kind,
        "lines": [
            {"line": number, "text": line} for number, line in enumerate(text.splitlines(), start=1)
        ],
    }


def citation(row: dict, first: int, last: int, result: dict | None = None) -> dict:
    return {
        "message_index": row["message_index"],
        "source_id": row["source_id"],
        "quote": "",
        "first_line": first,
        "last_line": last,
        "executed_result": result,
    }


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("mask", range(32))
def test_wire_retains_every_ordered_nonempty_span_and_original_bytes(
    ending: str, mask: int
) -> None:
    blanks = ["", "\t ", "\u00a0", "\u2003", " "]
    text = "".join(
        (f"actual-{index}" if mask & (1 << index) else blank) + ending
        for index, blank in enumerate(blanks)
    )
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": text}]
    sources = [row for row in indexed_public_evidence(messages) if row["message_index"] == 1]
    original = deepcopy(sources)
    template = PublicFactQuote.model_json_schema()
    saved_template = deepcopy(template)
    if not mask:
        with pytest.raises(ValueError, match="nonempty public sources"):
            bound_fact_evidence(template, sources)
        return
    schema = bound_fact_evidence(template, sources)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    lines = text.splitlines(keepends=True)
    for first in range(1, 6):
        for last in range(first, 6):
            proof = citation(sources[0], first, last)
            exact = "".join(lines[first - 1 : last])
            assert validator.is_valid(proof) == bool(exact.strip()), (first, last)
            assert selected_fact_quote(PublicFactQuote.model_validate(proof), messages) == exact
    assert sources == original
    assert template == saved_template
    assert messages[1]["content"] == text


@pytest.mark.parametrize("text", ["", "\n", "\t\r\n \r\n", "\u00a0\n\u2003"])
def test_wire_omits_empty_sources_without_borrowing_their_identity(text: str) -> None:
    empty = source(text)
    real = source("actual", 2)
    validator = Draft202012Validator(
        bound_fact_evidence(PublicFactQuote.model_json_schema(), [empty, real])
    )
    assert validator.is_valid(citation(real, 1, 1))
    assert not validator.is_valid(citation(empty, 1, 1))


@pytest.mark.parametrize(
    "change",
    [
        {"first_line": 1, "last_line": 1},
        {"first_line": 3, "last_line": 3},
        {"message_index": 2},
        {"source_id": "m2-s0"},
        {"quote": "model-retyped source"},
        {"first_line": 0},
        {"last_line": 4},
        {"executed_result": {"source_id": "m1-s0", "first_line": 1, "last_line": 2}},
    ],
)
def test_wire_refuses_blank_only_or_changed_metadata(change: dict) -> None:
    row = source("\r\nactual\r\n \r\n")
    validator = Draft202012Validator(
        bound_fact_evidence(PublicFactQuote.model_json_schema(), [row])
    )
    valid = citation(row, 1, 3)
    assert validator.is_valid(valid)
    assert not validator.is_valid(valid | change)


def test_wire_keeps_runtime_order_guard() -> None:
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": "a\nb"}]
    with pytest.raises(ValueError, match="range is unavailable"):
        selected_fact_quote(
            PublicFactQuote(message_index=1, source_id="m1-s0", first_line=2, last_line=1), messages
        )


@pytest.mark.parametrize(("first", "last"), [(1, 2), (1, 3), (2, 2), (2, 3)])
def test_executed_result_ranges_keep_nonempty_same_call_pairing(first: int, last: int) -> None:
    command = source("run actual command", 3, "executed_argument")
    result = source("\nactual result\n \n", 3)
    other = source("different call", 5)
    validator = Draft202012Validator(
        bound_fact_evidence(PublicFactQuote.model_json_schema(), [command, result, other])
    )
    pair = {"source_id": result["source_id"], "first_line": first, "last_line": last}
    proof = citation(command, 1, 1, pair)
    assert validator.is_valid(proof)
    for bad in [
        None,
        pair | {"source_id": other["source_id"]},
        pair | {"source_id": command["source_id"]},
        pair | {"first_line": 1, "last_line": 1},
        pair | {"first_line": 3, "last_line": 3},
        pair | {"last_line": 4},
    ]:
        assert not validator.is_valid(proof | {"executed_result": bad})


def test_executed_argument_cannot_borrow_another_calls_nonempty_result() -> None:
    command = source("run command", 3, "executed_argument")
    blank = source("\n \n", 3)
    other = source("different call", 5)
    schema = bound_fact_evidence(PublicFactQuote.model_json_schema(), [command, blank, other])
    assert [v["properties"]["source_id"]["const"] for v in schema["anyOf"]] == [other["source_id"]]


def test_schema_size_depends_on_blank_runs_not_line_pairs() -> None:
    rows = [
        source("\n" + "actual\n" * count + " \n" + "more\n" * count + "\n") for count in [10, 10000]
    ]
    schemas = [bound_fact_evidence(PublicFactQuote.model_json_schema(), [row]) for row in rows]
    assert [len(schema["anyOf"]) for schema in schemas] == [4, 4]
    assert all(
        "enum" not in variant["properties"]["first_line"]
        for schema in schemas
        for variant in schema["anyOf"]
    )
