import json
from copy import deepcopy
from typing import Literal

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualRejection,
    factual_request,
    validate_fact,
)
from gemma4_agent.trajectories.prefix_facts import (
    asserted_wrapper_order,
    observed_prefix_operations,
    prefix_order_review_checks,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def prefix_messages() -> list[dict]:
    source = '    pattern = "<%d>%s"\r\n    if labels is not None:\r\n        for label in labels:\r\n            value = pattern % (CODES[label], value)\r\n'
    return [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Inspect the shown source."},
        {
            "role": "tool",
            "name": "read_file",
            "content": json.dumps({"status": "ok", "filepath": "core.py", "content": source}),
        },
        {"role": "assistant", "content": "The labels wrap innermost."},
    ]


def compiled(messages: list[dict], order: Literal["innermost", "outermost"]) -> FactualClaim:
    operation = observed_prefix_operations(messages)[0]
    return FactualClaim(
        message_index=3,
        claim_quote=messages[3]["content"],
        evidence_indices=[2],
        kind="python_prefix_order",
        source_quote=operation["source_quote"],
        source_message_index=2,
        function_name="",
        expected_posonly=[],
        expected_regular=[],
        expected_kwonly=[],
        expected_exit_code=None,
        expected_test_counts={},
        expected_failed_ids=[],
        prefix_source_id=operation["source_id"],
        expected_wrapper_order=order,
    )


def test_static_format_order_refuses_wrong_words_without_executing_unknown_repository_values(
    prefix_messages: list[dict],
) -> None:
    operations = observed_prefix_operations(prefix_messages)
    assert len(operations) == 1
    assert "\r\n" in operations[0]["source_quote"]
    assert operations[0]["actual_wrapper_order"] == "outermost"
    assert operations[0]["new_slots_before_prior"] == 1
    wrong = compiled(prefix_messages, "innermost")
    with pytest.raises(FactualRejection, match="prepend the new wrapper outside"):
        validate_fact(wrong, prefix_messages)
    prefix_messages[3]["content"] = "The labels wrap outermost."
    assert validate_fact(compiled(prefix_messages, "outermost"), prefix_messages) == operations[0]


def test_prefix_wire_cannot_correct_the_original_word_or_invent_source(
    prefix_messages: list[dict],
) -> None:
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )
    request = factual_request("issue", prefix_messages, "policy", message_index=3)
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    fields = [
        v["properties"]
        for v in schema["properties"]["claims"]["items"]["anyOf"]
        if v["properties"]["kind"]["const"] == "python_prefix_order"
    ]
    assert len(fields) == 1
    assert fields[0]["expected_wrapper_order"]["const"] == "innermost"
    operation = observed_prefix_operations(prefix_messages)[0]
    assert fields[0]["source_quote"]["const"] == operation["source_quote"]
    wrong = compiled(prefix_messages, "outermost")
    with pytest.raises(ValueError, match="original order or earlier source binding"):
        validate_fact(wrong, prefix_messages)
    wrong.expected_wrapper_order = "innermost"
    wrong.prefix_source_id = "invented"
    with pytest.raises(ValueError, match="source binding"):
        validate_fact(wrong, prefix_messages)


@pytest.mark.parametrize(
    "replacement",
    [
        '    pattern = "%1000000000d%s"\n',
        '    pattern = "%d%s"\n    pattern = compute_format()\n',
        '    pattern = "%s%d"\n',
        '    pattern = "%d%s"\n    def hidden(pattern):\n        return pattern\n',
    ],
)
def test_unsupported_or_unstable_format_binding_has_no_executable_order_proof(
    prefix_messages: list[dict], replacement: str
) -> None:
    body = json.loads(prefix_messages[2]["content"])
    body["content"] = (
        replacement + "    for label in labels:\n        value = pattern % (CODES[label], value)\n"
    )
    prefix_messages[2]["content"] = json.dumps(body)
    assert observed_prefix_operations(prefix_messages) == []


@pytest.mark.parametrize(
    ("role", "name"), [("assistant", "read_file"), ("tool", "run_command"), ("tool", "edit_file")]
)
def test_unexecuted_proposals_commands_and_edit_metadata_cannot_become_wrapper_source(
    prefix_messages: list[dict], role: str, name: str
) -> None:
    prefix_messages[2]["role"] = role
    prefix_messages[2]["name"] = name
    assert observed_prefix_operations(prefix_messages) == []


def test_future_source_is_not_an_earlier_order_proof(prefix_messages: list[dict]) -> None:
    claim = compiled(prefix_messages, "innermost")
    prefix_messages[2], prefix_messages[3] = prefix_messages[3], prefix_messages[2]
    claim.message_index = 2
    claim.evidence_indices = [3]
    with pytest.raises(ValueError, match="future"):
        validate_fact(claim, prefix_messages)


@pytest.mark.parametrize(
    "text",
    [
        "Do labels wrap innermost?",
        "Check whether labels wrap innermost.",
        "I previously said labels wrap innermost.",
        "labels do not wrap innermost.",
        "Unknown values wrap innermost.",
    ],
)
def test_questions_plans_retractions_and_other_subjects_are_outside_the_narrow_assertion_form(
    text: str,
) -> None:
    assert asserted_wrapper_order(text, "labels") is None


@pytest.mark.parametrize(("word", "agrees"), [("innermost", False), ("outermost", True)])
def test_public_review_metadata_preserves_the_exact_proposition_and_earlier_source(
    prefix_messages: list[dict], word: str, agrees: bool
) -> None:
    from gemma4_agent.trajectories.natural import review_request

    prefix_messages[3]["content"] = f"The labels wrap {word}."
    original = deepcopy(prefix_messages)
    payload = json.loads(
        review_request("issue", prefix_messages, "policy", prefix_index=3)[1]["content"]
    )
    check = payload["bounded_prefix_order_checks"][0]
    source = check["earlier_source_candidates"][0]
    assert check["claim_source_id"] == "a3-content-0"
    assert check["original_assertion"] == prefix_messages[3]["content"]
    assert source["message_index"] == 2
    assert source["original_asserted_order"] == word
    assert source["actual_wrapper_order"] == "outermost"
    assert source["agrees_with_shown_construction"] is agrees
    assert source["source_quote"] in json.loads(prefix_messages[2]["content"])["content"]
    assert "\r\n" in source["source_quote"]
    assert payload["output_schema"]["properties"]["decision"]["enum"] == ["accept", "reject"]
    assert prefix_messages == original


def test_complete_review_keeps_each_order_claim_at_its_own_causal_boundary(
    prefix_messages: list[dict],
) -> None:
    from gemma4_agent.trajectories.natural import review_request

    source = prefix_messages.pop(2)
    prefix_messages.extend([source, {"role": "assistant", "content": "The labels wrap outermost."}])
    payload = json.loads(review_request("issue", prefix_messages, "policy")[1]["content"])
    checks = payload["bounded_prefix_order_checks"]
    assert [row["claim_message_index"] for row in checks] == [4]
    assert checks[0]["earlier_source_candidates"][0]["message_index"] == 3
    assert checks[0]["original_assertion"] == "The labels wrap outermost."


def test_pending_or_future_source_never_enters_prefix_order_metadata(
    prefix_messages: list[dict],
) -> None:
    from gemma4_agent.trajectories.natural import review_request

    source = prefix_messages.pop(2)
    prefix_messages.extend([source, {"role": "assistant", "content": "FUTURE_FINAL"}])
    request = review_request("issue", prefix_messages, "policy", prefix_index=2)
    assert "bounded_prefix_order_checks" not in json.loads(request[1]["content"])
    assert "FUTURE_FINAL" not in json.dumps(request)
    assert "CODES" not in json.dumps(request)


def test_source_candidates_are_advisory_and_do_not_choose_a_current_workspace_version(
    prefix_messages: list[dict],
) -> None:
    other = deepcopy(prefix_messages[2])
    body = json.loads(other["content"])
    body["content"] = body["content"].replace("<%d>%s", "[%d]%s")
    other["content"] = json.dumps(body)
    prefix_messages.insert(3, other)
    check = prefix_order_review_checks(prefix_messages)[0]
    candidates = check["earlier_source_candidates"]
    assert {row["format_literal"] for row in candidates} == {"<%d>%s", "[%d]%s"}
    assert {row["message_index"] for row in candidates} == {2, 3}
    assert "not a verdict" in check["scope"]
    assert "current workspace" in check["scope"]
    assert "decision" not in check


@pytest.mark.parametrize("name", ["run_command", "edit_file"])
def test_generated_command_and_edit_source_cannot_become_public_order_metadata(
    prefix_messages: list[dict], name: str
) -> None:
    prefix_messages[2]["name"] = name
    assert prefix_order_review_checks(prefix_messages) == []


def test_excess_ambiguous_order_sources_abort_instead_of_silently_dropping_candidates(
    prefix_messages: list[dict],
) -> None:
    messages = [
        *prefix_messages[:2],
        *[deepcopy(prefix_messages[2]) for _ in range(9)],
        prefix_messages[3],
    ]
    with pytest.raises(ValueError, match="exceeds its declared scope"):
        prefix_order_review_checks(messages)
