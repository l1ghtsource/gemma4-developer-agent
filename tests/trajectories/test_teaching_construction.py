import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories.agent import TOOLS
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.teaching_handoff import (
    CONSTRUCTION_SDK_TOOLS,
    audit_handoff_requests,
    handoff_request,
    handoff_view,
    new_handoff,
    record_handoff_response,
    record_handoff_result,
)
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


@pytest.fixture
def construction() -> SimpleNamespace:
    task = {
        "instance_id": "new-construction",
        "repo": "toy/construction",
        "base_commit": "a" * 40,
        "problem_statement": "Keep the requested behavior.",
    }
    hint = ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256="b" * 64,
        production_reference="PRIVATE_REFERENCE",
    )
    tools = [
        {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
        for n in TOOLS
    ]
    return SimpleNamespace(
        config=CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
        settings=NaturalSettings(teaching_mode="reference_solution", response_tokens=8192),
        ledger=new_handoff(
            task, "Original policy", tools, hint, "PRIVATE_POLICY", method="online_handoff_v2"
        ),
    )


def payload(name: str | None, arguments: Any = "{}", identifier: str = "call") -> dict[str, Any]:
    if name == "handoff_to_public" and identifier == "call":
        identifier = "private-handoff"
    message: dict[str, Any] = {
        "role": "assistant",
        "reasoning_content": "PRIVATE_CONSTRUCTION_THINKING",
        "content": "PRIVATE_CONTENT plus prose is preserved privately.",
    }
    if name is not None:
        message["tool_calls"] = [
            {
                "id": identifier,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
    return {
        "choices": [{"message": message, "finish_reason": "tool_calls" if name else "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }


def generate(s: SimpleNamespace, response: dict[str, Any]) -> None:
    s.ledger = record_handoff_response(
        s.config, s.settings, s.ledger, handoff_request(s.config, s.settings, s.ledger), response
    )


def observe(s: SimpleNamespace) -> None:
    call = handoff_view(s.ledger).pending_call
    assert call is not None
    s.ledger = record_handoff_result(
        s.ledger,
        {
            "role": "tool",
            "name": call["function"]["name"],
            "tool_call_id": call["id"],
            "content": "REAL_RECORDED_RESULT",
        },
    )


def test_private_declaration_is_closed_and_public_prefix_has_no_control_or_private_text(
    construction: SimpleNamespace,
) -> None:
    s = construction
    request = handoff_request(s.config, s.settings, s.ledger)
    assert {t["function"]["name"] for t in request["tools"]} == CONSTRUCTION_SDK_TOOLS | {
        "handoff_to_public"
    }
    assert "PRIVATE_REFERENCE" in json.dumps(request)
    generate(s, payload("edit_file"))
    observe(s)
    before = deepcopy(handoff_view(s.ledger).messages)
    generate(s, payload("handoff_to_public", identifier="private-transition"))
    view = handoff_view(s.ledger)
    assert view.phase == "public"
    assert view.pending_call is None
    assert view.messages == before
    assert view.tool_calls == 1
    assert view.turns == 2
    assert s.ledger.events[-1].message["tool_calls"][0]["id"] == "private-transition"
    request = handoff_request(s.config, s.settings, s.ledger)
    assert request["messages"] == before
    assert {t["function"]["name"] for t in request["tools"]} == set(TOOLS)
    assert "PRIVATE_" not in json.dumps(request)
    assert "handoff_to_public" not in json.dumps(request)
    with pytest.raises(ValueError, match="pending SDK result"):
        record_handoff_result(s.ledger, {"role": "tool", "tool_call_id": "private-transition"})


@pytest.mark.parametrize("name", ["run_command", "submit_patch", "arbitrary_callback"])
def test_disallowed_builder_actions_are_refused_before_any_event(
    construction: SimpleNamespace, name: str
) -> None:
    s = construction
    before = s.ledger.model_dump()
    with pytest.raises(ValueError, match="Unknown public tool"):
        generate(s, payload(name))
    assert s.ledger.model_dump() == before


@pytest.mark.parametrize(
    "arguments", ["[]", "null", "true", '{"command":"run"}', '{"x":1,"x":2}', "{} trailing", {}]
)
def test_typed_transition_never_accepts_nonempty_ambiguous_or_rewritten_arguments(
    construction: SimpleNamespace, arguments: Any
) -> None:
    s = construction
    generate(s, payload("read_file"))
    observe(s)
    before = s.ledger.model_dump()
    with pytest.raises(ValueError, match=r"handoff|Handoff|Extra data"):
        generate(s, payload("handoff_to_public", arguments))
    assert s.ledger.model_dump() == before


@pytest.mark.parametrize(
    "content", ['{"operation":"handoff_to_public"}', 'Summary\n{"operation":"handoff_to_public"}']
)
def test_text_control_has_no_typed_transition_fallback(
    construction: SimpleNamespace, content: str
) -> None:
    s = construction
    generate(s, payload("read_file"))
    observe(s)
    response = payload(None)
    response["choices"][0]["message"]["content"] = content
    with pytest.raises(ValueError, match="typed private handoff"):
        generate(s, response)


def test_control_cannot_precede_construction_pending_result_repeat_or_public_dispatch(
    construction: SimpleNamespace,
) -> None:
    s = construction
    with pytest.raises(ValueError, match="construction actions"):
        generate(s, payload("handoff_to_public"))
    generate(s, payload("read_file"))
    with pytest.raises(ValueError, match="before a result"):
        generate(s, payload("handoff_to_public"))
    observe(s)
    generate(s, payload("handoff_to_public"))
    with pytest.raises(ValueError, match="Unknown public tool"):
        generate(s, payload("handoff_to_public"))
    with pytest.raises(ValueError, match="completed public continuation"):
        audit_handoff_requests(s.config, s.settings, s.ledger)


def test_builder_action_boundary_leaves_only_typed_control_and_never_infers_transition(
    construction: SimpleNamespace,
) -> None:
    s = construction
    for i in range(40):
        generate(s, payload("read_file", identifier=str(i)))
        observe(s)
    request = handoff_request(s.config, s.settings, s.ledger)
    assert [t["function"]["name"] for t in request["tools"]] == ["handoff_to_public"]
    assert handoff_view(s.ledger).phase == "builder"
    generate(s, payload("handoff_to_public"))
    assert handoff_view(s.ledger).phase == "public"


def test_duplicate_parallel_control_cannot_be_accepted(construction: SimpleNamespace) -> None:
    s = construction
    generate(s, payload("read_file"))
    observe(s)
    response = payload("handoff_to_public")
    response["choices"][0]["message"]["tool_calls"].append(
        payload("edit_file")["choices"][0]["message"]["tool_calls"][0]
    )
    with pytest.raises(ValueError, match="one SDK action"):
        generate(s, response)


@pytest.mark.parametrize("identifier", ["", "builder-action"])
def test_private_control_identifier_is_real_and_unique(
    construction: SimpleNamespace, identifier: str
) -> None:
    s = construction
    generate(s, payload("read_file", identifier="builder-action"))
    observe(s)
    with pytest.raises(ValueError, match="identifier is empty or reused"):
        generate(s, payload("handoff_to_public", identifier=identifier))
