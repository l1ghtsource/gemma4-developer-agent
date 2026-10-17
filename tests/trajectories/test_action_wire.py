import hashlib
import json
from copy import deepcopy
from typing import Any

import pytest

from gemma4_agent.trajectories.action_guidance import (
    ActionGuidanceLedger,
    audit_action_guidance,
    guidance_request,
    guidance_view,
    new_action_guidance,
    record_guidance_response,
    record_guidance_result,
)
from gemma4_agent.trajectories.action_wire import (
    action_wire_response_format,
    action_wire_schema,
    parse_action_wire,
    require_actor_wire_choice,
    sdk_argument_schema,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


@pytest.fixture
def wire_tools() -> list[dict[str, Any]]:
    parameters = {
        "read_file": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string"},
                "start_line": {"type": "integer", "nullable": True},
                "end_line": {"type": "integer", "nullable": True},
            },
            "required": ["filepath"],
        },
        "edit_file": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["filepath", "old_string", "new_string"],
        },
        "submit_patch": {"type": "object", "properties": {}},
    }
    return [
        {"type": "function", "function": {"name": name, "parameters": schema}}
        for name, schema in parameters.items()
    ]


def wire_response(
    frame: dict[str, Any] | str, thinking: str | None = "Native field"
) -> dict[str, Any]:
    return {
        "id": "new-wire-response",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": frame if isinstance(frame, str) else json.dumps(frame),
                    "reasoning": thinking,
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


def test_private_schema_retains_sdk_and_supports_nullable(wire_tools: list[dict[str, Any]]) -> None:
    before = deepcopy(wire_tools)
    schema = sdk_argument_schema(wire_tools, "read_file")
    assert schema["properties"]["start_line"] == {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    assert schema["additionalProperties"] is False
    assert wire_tools == before
    response = wire_response(
        {"function": "read_file", "arguments": {"filepath": "a.py", "start_line": None}}
    )
    parsed = parse_action_wire(response, wire_tools, actor=False)
    assert (
        json.loads(parsed.message["tool_calls"][0]["function"]["arguments"])["start_line"] is None
    )


def test_actor_can_choose_real_read_before_proposed_mutation(
    wire_tools: list[dict[str, Any]],
) -> None:
    proposal = {
        "name": "edit_file",
        "arguments": json.dumps({"filepath": "a.py", "old_string": "old", "new_string": "new"}),
    }
    raw = wire_response(
        {
            "operation": "read_public_source",
            "function": "read_file",
            "arguments": {"filepath": "other.py", "start_line": 2},
        }
    )
    parsed = parse_action_wire(raw, wire_tools, actor=True)
    require_actor_wire_choice(parsed, proposal)
    assert parsed.message["tool_calls"][0]["function"]["name"] == "read_file"
    schema = action_wire_schema(wire_tools, proposal=proposal)
    assert {s["properties"]["operation"]["const"] for s in schema["oneOf"]} == {
        "execute_proposal",
        "read_public_source",
    }
    assert schema["oneOf"][0]["properties"]["arguments"] == {
        "type": "object",
        "properties": {
            key: {"const": value} for key, value in json.loads(proposal["arguments"]).items()
        },
        "required": list(json.loads(proposal["arguments"])),
        "additionalProperties": False,
    }


def test_current_action_schema_binds_each_value_and_requires_every_original_key(
    wire_tools: list[dict[str, Any]],
) -> None:
    from jsonschema import Draft202012Validator

    args = {"filepath": "a.py", "old_string": " old\r\n", "new_string": " new\r\n"}
    schema = action_wire_schema(
        wire_tools, proposal={"name": "edit_file", "arguments": json.dumps(args)}
    )
    validator = Draft202012Validator(schema)
    original = {"operation": "execute_proposal", "function": "edit_file", "arguments": args}
    assert validator.is_valid(original)
    for changed in [{"filepath": "a.py"}, {**args, "extra": 0}, {**args, "old_string": "old\r\n"}]:
        assert not validator.is_valid({**original, "arguments": changed})


def test_exact_wire_literals_native_reasoning_and_raw_body_are_preserved(
    wire_tools: list[dict[str, Any]],
) -> None:
    arguments = {
        "filepath": "a.py",
        "old_string": "  old\r\n\u0394\n",
        "new_string": "  new\r\n\u0394\n",
    }
    body = json.dumps(
        {"operation": "execute_proposal", "function": "edit_file", "arguments": arguments},
        ensure_ascii=True,
    )
    raw = wire_response(body, "Original native reasoning\r\n\u0394.")
    before = deepcopy(raw)
    parsed = parse_action_wire(raw, wire_tools, actor=True)
    require_actor_wire_choice(
        parsed,
        {"name": "edit_file", "arguments": json.dumps(dict(reversed(list(arguments.items()))))},
    )
    assert raw == before
    assert parsed.original_content == body
    assert parsed.message["reasoning_content"] == "Original native reasoning\r\n\u0394."
    assert parsed.message["content"] == ""
    assert json.loads(parsed.message["tool_calls"][0]["function"]["arguments"]) == arguments


@pytest.mark.parametrize("change", ["leading", "trailing", "newline", "function"])
def test_actor_mutation_never_trims_or_repairs_binding(
    wire_tools: list[dict[str, Any]], change: str
) -> None:
    args = {"filepath": "a.py", "old_string": "old", "new_string": "new"}
    proposal = {"name": "edit_file", "arguments": json.dumps(args)}
    changed = {
        **args,
        "old_string": {
            "leading": " old",
            "trailing": "old ",
            "newline": "old\n",
            "function": "old",
        }[change],
    }
    frame = {"operation": "execute_proposal", "function": "edit_file", "arguments": changed}
    if change == "function":
        frame.update(function="read_file", arguments={"filepath": "a.py"})
    parsed = parse_action_wire(wire_response(frame), wire_tools, actor=True)
    with pytest.raises(ValueError, match="differs"):
        require_actor_wire_choice(parsed, proposal)


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('ordinary prose {"function":"submit_patch","arguments":{}}', "Expecting value"),
        ('```json\n{"function":"submit_patch","arguments":{}}\n```', "Expecting value"),
        ('{"function":"submit_patch","function":"submit_patch","arguments":{}}', "repeats"),
        (
            '{"function":"read_file","arguments":{"filepath":"a.py","start_line":1e999}}',
            "finite JSON object",
        ),
        ('{"function":"read_file","arguments":{"filepath":"a.py","start_line":NaN}}', "non-finite"),
        ('{"function":"submit_patch","arguments":{},"reasoning":"Invented thinking"}', "framing"),
        ("[]", "finite JSON object"),
    ],
)
def test_closed_body_refuses_extraction_duplicates_nonfinite_and_embedded_thinking(
    wire_tools: list[dict[str, Any]], body: str, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        parse_action_wire(wire_response(body), wire_tools, actor=False)


@pytest.mark.parametrize(
    "args",
    [
        {"filepath": 1},
        {"filepath": "a.py", "extra": "x"},
        {"filepath": "a.py", "start_line": 2.0},
        {"filepath": "a.py", "start_line": True},
    ],
)
def test_original_sdk_profile_refuses_invalid_arguments(
    wire_tools: list[dict[str, Any]], args: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="original SDK profile"):
        parse_action_wire(
            wire_response({"function": "read_file", "arguments": args}), wire_tools, actor=False
        )


@pytest.mark.parametrize(
    ("operation", "function"),
    [("read_public_source", "submit_patch"), ("callback", "read_file"), ([], "read_file")],
)
def test_deferral_is_not_a_generic_callback(
    wire_tools: list[dict[str, Any]], operation: Any, function: str
) -> None:
    with pytest.raises(ValueError, match=r"only the original read_file|unknown operation"):
        parse_action_wire(
            wire_response({"operation": operation, "function": function, "arguments": {}}),
            wire_tools,
            actor=True,
        )


def test_missing_native_reasoning_is_never_filled_from_wire(
    wire_tools: list[dict[str, Any]],
) -> None:
    parsed = parse_action_wire(
        wire_response({"function": "submit_patch", "arguments": {}}, None), wire_tools, actor=False
    )
    assert "reasoning_content" not in parsed.message
    assert parsed.message["content"] == ""
    with pytest.raises(ValueError, match="current private proposal"):
        require_actor_wire_choice(parsed, None)


@pytest.mark.parametrize("other", ["Different native field", ["not a string"]])
def test_ambiguous_native_reasoning_is_not_silently_recombined(
    wire_tools: list[dict[str, Any]],
    other: Any,
) -> None:
    raw = wire_response({"function": "submit_patch", "arguments": {}})
    raw["choices"][0]["message"]["reasoning_content"] = other
    with pytest.raises(ValueError, match="native reasoning fields"):
        parse_action_wire(raw, wire_tools, actor=False)


@pytest.mark.parametrize("change", ["length", "identity", "native_call"])
def test_incomplete_or_dual_wire_response_refuses(
    wire_tools: list[dict[str, Any]], change: str
) -> None:
    raw = wire_response({"function": "submit_patch", "arguments": {}})
    if change == "length":
        raw["choices"][0]["finish_reason"] = "length"
    elif change == "identity":
        raw.pop("id")
    else:
        raw["choices"][0]["message"]["tool_calls"] = [{"id": "extra"}]
    with pytest.raises(ValueError, match=r"missing, truncated|identified assistant"):
        parse_action_wire(raw, wire_tools, actor=False)


def test_response_format_is_explicit_without_changing_original_tools(
    wire_tools: list[dict[str, Any]],
) -> None:
    before = deepcopy(wire_tools)
    payload = action_wire_response_format(wire_tools)
    assert payload["type"] == "json_schema"
    assert payload["json_schema"]["strict"] is True
    assert len(payload["json_schema"]["schema"]["oneOf"]) == 3
    assert wire_tools == before
    altered = deepcopy(wire_tools)
    altered[0]["function"]["parameters"]["properties"]["filepath"] = {
        "$ref": "https://example.invalid/source"
    }
    with pytest.raises(ValueError, match="inline"):
        action_wire_response_format(altered)


@pytest.fixture
def json_guidance(
    wire_tools: list[dict[str, Any]],
) -> tuple[CollectionConfig, NaturalSettings, ActionGuidanceLedger]:
    task = {
        "instance_id": "new-json-read-deferral",
        "repo": "toy/json-wire",
        "base_commit": "b" * 40,
        "problem_statement": "Implement the requested behavior with a public source check.",
    }
    reference = "PRIVATE_REFERENCE_FOR_NEW_JSON_WIRE"
    hint = ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(reference.encode()).hexdigest(),
        production_reference=reference,
    )
    return (
        CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
        NaturalSettings(teaching_mode="reference_solution"),
        new_action_guidance(
            task,
            "PUBLIC_POLICY",
            wire_tools,
            hint,
            "PRIVATE_GUIDE_POLICY",
            "PRIVATE_ACTOR_POLICY",
            action_binding="json_proposal_or_read_v1",
        ),
    )


def test_complete_phase_ledger_read_deferral_raw_native_reasoning_and_unhinted_final(
    json_guidance: tuple[CollectionConfig, NaturalSettings, ActionGuidanceLedger],
) -> None:
    config, settings, ledger = json_guidance
    edit = {
        "function": "edit_file",
        "arguments": {"filepath": "a.py", "old_string": "old", "new_string": "new"},
    }
    identity = 0

    def generated(frame: dict[str, Any] | str, *, final: bool = False) -> None:
        nonlocal ledger, identity
        raw = wire_response(frame, "Actual synthetic native field\r\nPreserved unchanged.")
        raw["id"] = "new-phase-" + str(identity)
        identity += 1
        request = guidance_request(config, settings, ledger)
        assert not request.get("tools")
        assert not request.get("tool_choice")
        assert bool(request.get("response_format")) is not final
        before = deepcopy(raw)
        ledger = record_guidance_response(config, settings, ledger, request, raw)
        assert raw == before
        assert ledger.events[-1].response == raw

    def result() -> None:
        nonlocal ledger
        call = guidance_view(ledger).pending_call
        assert call is not None
        ledger = record_guidance_result(
            ledger,
            {
                "role": "tool",
                "name": call["function"]["name"],
                "tool_call_id": call["id"],
                "content": "NEW_DECLARED_MOCK_RESULT",
            },
        )

    initial = guidance_request(config, settings, ledger)
    assert "PRIVATE_REFERENCE_FOR_NEW_JSON_WIRE" in initial["messages"][1]["content"]
    assert "existing_sdk_declarations" in initial["messages"][1]["content"]
    generated(edit)
    actor = guidance_request(config, settings, ledger)
    assert "PRIVATE_REFERENCE_FOR_NEW_JSON_WIRE" not in json.dumps(actor)
    generated(
        {
            "operation": "read_public_source",
            "function": "read_file",
            "arguments": {"filepath": "a.py"},
        }
    )
    pending_call = guidance_view(ledger).pending_call
    assert pending_call is not None
    assert pending_call["function"]["name"] == "read_file"
    result()
    generated(edit)
    generated({"operation": "execute_proposal", **edit})
    result()
    generated({"function": "submit_patch", "arguments": {}})
    generated({"operation": "execute_proposal", "function": "submit_patch", "arguments": {}})
    result()
    final_request = guidance_request(config, settings, ledger)
    assert final_request["messages"] == guidance_view(ledger).messages
    assert "PRIVATE_ACTOR_POLICY" not in json.dumps(final_request)
    generated("The requested change is submitted.", final=True)
    proof = audit_action_guidance(config, settings, ledger)
    assert proof["schema"] == "json_action_guidance_audit_v1"
    assert proof["actor_turns"] == 4
    assert proof["guide_calls"] == 3
    assert proof["sdk_actions"] == 3
    assert proof["native_reasoning_preserved_without_JSON_or_prose_reconstruction"]
    assert proof["all_actor_fields_and_actual_actions_results_retained"] is False
    assert proof["training_qualified"] is False


def test_actor_cannot_execute_different_mutation_or_receive_a_filled_call(
    json_guidance: tuple[CollectionConfig, NaturalSettings, ActionGuidanceLedger],
) -> None:
    config, settings, ledger = json_guidance
    guide = wire_response(
        {
            "function": "edit_file",
            "arguments": {"filepath": "a.py", "old_string": "old", "new_string": "new"},
        }
    )
    guide["id"] = "new-bound-guide"
    ledger = record_guidance_response(
        config, settings, ledger, guidance_request(config, settings, ledger), guide
    )
    request = guidance_request(config, settings, ledger)
    wrong = wire_response(
        {
            "operation": "execute_proposal",
            "function": "edit_file",
            "arguments": {"filepath": "a.py", "old_string": "old\n", "new_string": "new"},
        }
    )
    with pytest.raises(ValueError, match="differs from the current proposal"):
        record_guidance_response(config, settings, ledger, request, wrong)
    missing = wire_response({"operation": "execute_proposal"})
    with pytest.raises(ValueError, match="framing"):
        record_guidance_response(config, settings, ledger, request, missing)
    assert guidance_view(ledger).phase == "actor"
    assert len(guidance_view(ledger).messages) == 2


def test_post_submit_json_action_is_not_a_final_answer(
    json_guidance: tuple[CollectionConfig, NaturalSettings, ActionGuidanceLedger],
) -> None:
    config, settings, ledger = json_guidance
    frames = [
        {"function": "submit_patch", "arguments": {}},
        {"operation": "execute_proposal", "function": "submit_patch", "arguments": {}},
    ]
    for index, frame in enumerate(frames):
        raw = wire_response(frame)
        raw["id"] = "new-submit-" + str(index)
        ledger = record_guidance_response(
            config, settings, ledger, guidance_request(config, settings, ledger), raw
        )
    call = guidance_view(ledger).pending_call
    assert call is not None
    ledger = record_guidance_result(
        ledger,
        {
            "role": "tool",
            "name": "submit_patch",
            "tool_call_id": call["id"],
            "content": "NEW_DECLARED_SUBMISSION",
        },
    )
    with pytest.raises(ValueError, match="real post-submit final"):
        record_guidance_response(
            config,
            settings,
            ledger,
            guidance_request(config, settings, ledger),
            wire_response(frames[-1]),
        )
