import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual import factual_request
from gemma4_agent.trajectories.factual_stage import audit_grounded_stage, with_evidence_notes
from gemma4_agent.trajectories.natural import NaturalSettings, review_natural, review_request
from gemma4_agent.trajectories.prefix_scope import with_prefix_scope
from gemma4_agent.trajectories.public_review_context import public_tool_contract


@pytest.fixture
def tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Public contract: test paths are read-only. Use /tmp for checks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {"type": "string", "description": "Observed production path."},
                        "content": {"type": "string"},
                    },
                    "required": ["filepath", "content"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_patch",
                "description": "Submit once. No later tools.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
    ]


@pytest.fixture
def messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Do not change existing tests."},
        {"role": "user", "content": "Fix the public behavior."},
        {"role": "assistant", "content": "Test paths are read-only under my declared tools."},
        {"role": "tool", "content": "PENDING_RESULT_NOT_YET_AVAILABLE"},
        {"role": "assistant", "content": "FUTURE_FINAL_NOT_YET_AVAILABLE"},
    ]


@pytest.mark.parametrize("prefix_index", [None, 2])
def test_public_contract_fills_missing_actor_context_without_changing_review_target(
    tools: list[dict[str, Any]], messages: list[dict[str, Any]], prefix_index: int | None
) -> None:
    before = deepcopy((tools, messages))
    legacy = review_request("Original issue", messages, "REVIEW_POLICY", prefix_index=prefix_index)
    request = review_request(
        "Original issue", messages, "REVIEW_POLICY", prefix_index=prefix_index, actor_tools=tools
    )
    payload = json.loads(request[-1]["content"])
    contract = payload.pop("actor_public_tool_contract")
    assert payload == json.loads(legacy[-1]["content"])
    assert contract["declarations"] == tools
    assert request[0] == legacy[0]
    assert (tools, messages) == before
    assert not any("tools" in row for row in request)
    if prefix_index is not None:
        assert "PENDING_RESULT_NOT_YET_AVAILABLE" not in json.dumps(request)
        assert "FUTURE_FINAL_NOT_YET_AVAILABLE" not in json.dumps(request)


def test_contract_retains_parameter_guards_order_and_literal_text(
    tools: list[dict[str, Any]],
) -> None:
    tools[0]["function"]["parameters"]["properties"]["content"]["description"] = (
        'Literal {x}\r\n"y"'
    )
    contract = public_tool_contract(tools)
    assert contract["declarations"] == tools
    tools[0]["function"]["description"] = "Altered after capture"
    assert contract["declarations"][0]["function"]["description"] != "Altered after capture"


@pytest.mark.parametrize("change", ["description", "parameter", "order", "remove"])
def test_actual_tool_context_change_changes_recomputed_binding(
    tools: list[dict[str, Any]], change: str
) -> None:
    original = public_tool_contract(tools)
    changed = deepcopy(tools)
    if change == "description":
        changed[0]["function"]["description"] = "Tests writable"
    elif change == "parameter":
        changed[0]["function"]["parameters"]["additionalProperties"] = True
    elif change == "order":
        changed.reverse()
    else:
        changed.pop()
    assert (
        public_tool_contract(changed)["parsed_declarations_sha256"]
        != original["parsed_declarations_sha256"]
    )


@pytest.mark.parametrize(
    "change", ["empty", "duplicate", "name", "description", "parameters", "type"]
)
def test_requested_public_tool_context_refuses_incomplete_declarations(
    tools: list[dict[str, Any]], change: str
) -> None:
    if change == "empty":
        tools.clear()
    elif change == "duplicate":
        tools.append(deepcopy(tools[0]))
    elif change == "type":
        tools[0]["type"] = "unknown"
    elif change == "name":
        tools[0]["function"]["name"] = "not a function"
    else:
        tools[0]["function"].pop(change)
    with pytest.raises(ValueError, match="Public review"):
        public_tool_contract(tools)


def test_fallible_brief_and_scope_metadata_do_not_drop_or_promote_tool_contract(
    tools: list[dict[str, Any]], messages: list[dict[str, Any]]
) -> None:
    original = review_request("issue", messages, "policy", prefix_index=2, actor_tools=tools)
    updated = with_prefix_scope(
        with_evidence_notes(original, {"notes": [], "limitations": "No runtime proof."}),
        {"questions": []},
    )
    payload = json.loads(updated[-1]["content"])
    assert (
        payload["actor_public_tool_contract"]
        == json.loads(original[-1]["content"])["actor_public_tool_contract"]
    )
    assert payload["pending_generated_message"]["content"] == messages[2]["content"]
    assert payload["pending_results_and_future_messages"] == "UNAVAILABLE"


def test_public_auditor_refuses_an_altered_actor_guard_before_trusting_judgment(
    tmp_path: Path, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
) -> None:
    expected = review_request("issue", messages, "policy", prefix_index=2, actor_tools=tools)
    changed = deepcopy(tools)
    changed[0]["function"]["description"] = "All test paths writable"
    actual = review_request("issue", messages, "policy", prefix_index=2, actor_tools=changed)
    (tmp_path / "effective_request.json").write_text(json.dumps(actual))
    with pytest.raises(ValueError, match="altered or non-public inputs"):
        audit_grounded_stage(
            CollectionConfig(docker_host="mock", gemma_tokenizer="mock"),
            expected,
            messages,
            tmp_path,
            message_index=2,
        )


@pytest.mark.parametrize("rejected", [False, True])
def test_public_route_receives_original_tools_and_preserves_semantic_veto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    rejected: bool,
) -> None:
    from gemma4_agent.trajectories import factual_stage

    seen = []

    async def stage(*args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        payload = json.loads(args[1][-1]["content"])
        assert payload["actor_public_tool_contract"]["declarations"] == tools
        seen.append(payload)
        if "pending_generated_message" in payload:
            return json.dumps(
                {
                    "decision": "reject" if rejected else "accept",
                    "uses_only_available_evidence": True,
                    "no_future_observation_claims": True,
                    "problems": ["Actual unsupported runtime assertion."] if rejected else [],
                }
            ), {}
        return json.dumps(
            {
                "decision": "accept",
                "obligations": [
                    {
                        "issue_start_line": 1,
                        "issue_end_line": 1,
                        "status": "fulfilled",
                        "evidence_message_indices": [3],
                        "explanation": "Synthetic actual observation for this route test.",
                    }
                ],
                "reasoning_matches_actions": True,
                "reasoning_is_substantive": True,
                "observed_claims_supported": True,
                "checks_meaningful": True,
                "checks_not_weakened_to_match_implementation": True,
                "no_solution_extraction": True,
                "problems": [],
            }
        ), {}

    monkeypatch.setattr(factual_stage, "call_grounded_stage", stage)
    run = review_natural(
        CollectionConfig(docker_host="mock", gemma_tokenizer="mock"),
        {"problem_statement": "Original issue"},
        messages,
        tmp_path,
        "prefix policy",
        "full policy",
        actor_tools=tools,
    )
    if rejected:
        with pytest.raises(ValueError, match="unsupported runtime"):
            asyncio.run(run)
        assert len(seen) == 1
    else:
        asyncio.run(run)
        assert len(seen) == 4


def test_opt_in_is_explicit_and_does_not_broaden_factual_evidence(
    messages: list[dict[str, Any]],
) -> None:
    assert NaturalSettings().public_review_context == "messages_only"
    assert (
        NaturalSettings(public_review_context="actor_tools_v1").public_review_context
        == "actor_tools_v1"
    )
    assert (
        "actor_public_tool_contract"
        not in review_request("issue", messages, "policy")[-1]["content"]
    )
    assert (
        "actor_public_tool_contract"
        not in factual_request("issue", messages, "policy")[-1]["content"]
    )
