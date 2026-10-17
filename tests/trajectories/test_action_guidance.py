import asyncio
import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories import action_guidance_rollout as route
from gemma4_agent.trajectories.action_guidance import (
    audit_action_guidance,
    bound_action_tool,
    guidance_request,
    guidance_view,
    new_action_guidance,
    record_guidance_response,
    record_guidance_result,
)
from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


def response(
    name: str | None,
    identifier: str,
    *,
    thinking: str = "",
    content: str = "",
    arguments: str = "{}",
    used: int = 10,
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "reasoning_content": thinking,
        "content": content,
    }
    if name:
        message["tool_calls"] = [
            {
                "id": identifier,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ]
    return {
        "id": "response-" + identifier,
        "choices": [{"message": message, "finish_reason": "tool_calls" if name else "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": used},
    }


@pytest.fixture
def guided() -> SimpleNamespace:
    task = {
        "instance_id": "new-prospective",
        "repo": "toy/new",
        "base_commit": "a" * 40,
        "problem_statement": "Fix the reported behavior.",
    }
    hint = ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(
            b"FULL_PRIVATE_REFERENCE_NOT_ACTOR_INPUT"
        ).hexdigest(),
        production_reference="FULL_PRIVATE_REFERENCE_NOT_ACTOR_INPUT",
    )
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
        for name in ["run_command", "read_file", "edit_file", "submit_patch"]
    ]
    return SimpleNamespace(
        task=task,
        config=CollectionConfig(
            docker_host="unused", gemma_tokenizer="unused", student=StudentLimits(tool_calls=60)
        ),
        settings=NaturalSettings(teaching_mode="reference_solution", response_tokens=8192),
        ledger=new_action_guidance(
            task,
            "ORIGINAL_PUBLIC_POLICY",
            tools,
            hint,
            "PRIVATE_GUIDE_POLICY",
            "PRIVATE_ACTOR_POLICY",
        ),
    )


def generate(s: SimpleNamespace, payload: dict[str, Any]) -> None:
    s.ledger = record_guidance_response(
        s.config, s.settings, s.ledger, guidance_request(s.config, s.settings, s.ledger), payload
    )


def observe(s: SimpleNamespace) -> None:
    call = guidance_view(s.ledger).pending_call
    assert call is not None
    s.ledger = record_guidance_result(
        s.ledger,
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": "ACTUAL_RECORDED_OBSERVATION",
        },
    )


def test_private_guide_proposal_is_not_an_observation_or_actor_history(
    guided: SimpleNamespace,
) -> None:
    s = guided
    first = guidance_request(s.config, s.settings, s.ledger)
    assert "FULL_PRIVATE_REFERENCE_NOT_ACTOR_INPUT" in json.dumps(first)
    raw_args = '{ "command": "prospective only" }'
    generate(
        s,
        response(
            "run_command",
            "private-0",
            thinking="PRIVATE_RATIONALE",
            content="PRIVATE_GUIDE_CONTENT",
            arguments=raw_args,
        ),
    )
    assert len(guidance_view(s.ledger).messages) == 2
    request = guidance_request(s.config, s.settings, s.ledger)
    text = json.dumps(request)
    assert "prospective only" in text
    assert all(
        marker not in text
        for marker in [
            "FULL_PRIVATE_REFERENCE",
            "PRIVATE_RATIONALE",
            "PRIVATE_GUIDE_CONTENT",
            "private-0",
        ]
    )
    assert guidance_view(s.ledger).proposal == {"name": "run_command", "arguments": raw_args}
    generate(
        s,
        response(
            "read_file",
            "actual-0",
            thinking="Actual actor hypothesis.\r\nKeep original text.",
            arguments='{"filepath":"module.py"}',
        ),
    )
    pending = guidance_view(s.ledger).pending_call
    assert pending is not None
    assert pending["function"]["name"] == "read_file"
    with pytest.raises(ValueError, match="before an SDK result"):
        guidance_request(s.config, s.settings, s.ledger)
    observe(s)
    assert (
        guidance_view(s.ledger).messages[2]["reasoning_content"].endswith("\r\nKeep original text.")
    )
    following = guidance_request(s.config, s.settings, s.ledger)
    assert "ACTUAL_RECORDED_OBSERVATION" in json.dumps(following)
    assert "PRIVATE_RATIONALE" not in json.dumps(following)


def test_actor_may_ignore_proposal_and_final_has_no_new_guide_or_private_hint(
    guided: SimpleNamespace,
) -> None:
    s = guided
    generate(s, response("read_file", "proposal"))
    generate(s, response("submit_patch", "actual-submit", thinking="Own genuine diagnosis."))
    observe(s)
    request = guidance_request(s.config, s.settings, s.ledger)
    assert request["messages"] == guidance_view(s.ledger).messages
    assert "tools" not in request
    assert "PRIVATE_" not in json.dumps(request)
    generate(
        s,
        response(None, "final", content="Real final answer.", thinking="Original final thinking."),
    )
    proof = audit_action_guidance(s.config, s.settings, s.ledger)
    assert proof["actor_turns"] == 2
    assert proof["guide_calls"] == proof["sdk_actions"] == 1
    assert proof["actor_completion_tokens"] == 20
    assert proof["private_guide_completion_tokens"] == 10
    assert not proof["training_qualified"]
    assert proof["data_consistency_not_origin_or_semantic_authentication"]
    assert proof["fresh_replay_native_mask_stop_budget_and_full_quality_gates_required"]
    with pytest.raises(ValueError, match="after the actor ceiling/final"):
        guidance_request(s.config, s.settings, s.ledger)
    with pytest.raises(ValueError, match="out of order"):
        record_guidance_result(s.ledger, {"role": "tool", "content": "INVENTED_AFTER_FINAL"})


@pytest.mark.parametrize(
    "arguments", ["[]", '{"x":1,"x":2}', '{"x":NaN}', "{} trailing", "x" * 32769]
)
def test_unparseable_duplicate_nonobject_or_oversized_proposals_refuse_without_fallback(
    guided: SimpleNamespace, arguments: str
) -> None:
    with pytest.raises(ValueError, match=r"object|JSON|Extra data"):
        generate(guided, response("read_file", "proposal", arguments=arguments))
    assert not guided.ledger.events


@pytest.mark.parametrize(
    "mutation", ["length", "role", "usage", "boolean_usage", "parallel", "unknown_tool", "empty_id"]
)
def test_malformed_or_uncosted_guidance_never_creates_an_actor_action(
    guided: SimpleNamespace, mutation: str
) -> None:
    raw = response("read_file", "guide")
    if mutation == "length":
        raw["choices"][0]["finish_reason"] = "length"
    elif mutation == "role":
        raw["choices"][0]["message"]["role"] = "tool"
    elif mutation == "usage":
        raw["usage"] = None
    elif mutation == "boolean_usage":
        raw["usage"]["completion_tokens"] = True
    elif mutation == "parallel":
        raw["choices"][0]["message"]["tool_calls"] *= 2
    else:
        call = raw["choices"][0]["message"]["tool_calls"][0]
        if mutation == "unknown_tool":
            call["function"]["name"] = "callback"
        else:
            call["id"] = ""
    with pytest.raises(ValueError, match=r"response|usage|call|tool|ID|completion"):
        generate(guided, raw)
    assert not guided.ledger.events


def test_causal_request_tampering_and_pending_proposal_ids_refuse(guided: SimpleNamespace) -> None:
    s = guided
    request = guidance_request(s.config, s.settings, s.ledger)
    request["messages"].append({"role": "user", "content": "FUTURE_RESULT"})
    with pytest.raises(ValueError, match="exact task/prefix"):
        record_guidance_response(
            s.config, s.settings, s.ledger, request, response("read_file", "guide")
        )
    generate(s, response("read_file", "guide"))
    with pytest.raises(ValueError, match="duplicate"):
        generate(s, response("read_file", "guide"))
    with pytest.raises(ValueError, match="incomplete"):
        audit_action_guidance(s.config, s.settings, s.ledger)


def test_actor_and_factory_guide_budgets_are_separate_and_real_caps_are_clamped(
    guided: SimpleNamespace,
) -> None:
    s = guided
    generate(s, response("read_file", "g0", used=20))
    generate(s, response("read_file", "a0", used=8191))
    observe(s)
    request = guidance_request(s.config, s.settings, s.ledger)
    assert request["max_tokens"] == 2048
    generate(s, response("read_file", "g1", used=20))
    request = guidance_request(s.config, s.settings, s.ledger)
    assert request["max_tokens"] == 1
    with pytest.raises(ValueError, match="actual request ceiling"):
        generate(s, response("submit_patch", "a1", used=2))
    assert guidance_view(s.ledger).actor_completion_tokens == 8191


def test_factory_guide_exhaustion_has_no_unassisted_fallback(guided: SimpleNamespace) -> None:
    s = guided
    for i in range(8):
        generate(s, response("read_file", "guide-" + str(i), used=2048))
        generate(s, response("read_file", "actor-" + str(i)))
        observe(s)
    with pytest.raises(ValueError, match="Private guide budget exhausted"):
        guidance_request(s.config, s.settings, s.ledger)
    assert guidance_view(s.ledger).actor_completion_tokens == 80


@pytest.fixture
def mock_route(
    guided: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    s = guided
    s.directory = tmp_path / "fresh-guided-actor"
    s.requests, s.executed = [], []
    s.contexts = s.stopped = 0
    s.failure = None
    s.binding = "advisory"
    s.ctx = SimpleNamespace(patch_submitted=False, submitted_patch=None)
    s.patch = "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-return 1\n+return 2\n"

    def stop() -> None:
        s.stopped += 1

    s.ctx.stop_agent_session = stop

    def make_context(*args: Any, **kwargs: Any) -> SimpleNamespace:
        s.contexts += 1
        return s.ctx

    def instrument(ctx: Any, directory: Path, **kwargs: Any) -> dict[str, Any]:
        def execute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            s.executed.append(name)
            if name == "submit_patch":
                ctx.patch_submitted = True
                ctx.submitted_patch = s.patch
            result = {"status": "ok", "stdout": "ACTUAL_MOCK_SDK_RESULT", "exit_code": 0}
            with (directory / "tools.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "tool": name,
                            "arguments": arguments,
                            "positional": [],
                            "result": result,
                            "wall_s": 0.01,
                        }
                    )
                    + "\n"
                )
            return result

        return {
            t["function"]["name"]: (lambda name=t["function"]["name"], **args: execute(name, args))
            for t in s.ledger.public_tools
        }

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        i = len(s.requests)
        s.requests.append(body)
        thought = "Original native actor diagnosis from actual observations, followed by a focused prospective check and real correction."
        payloads = [
            response(
                "run_command",
                "g0",
                thinking="PRIVATE_GUIDE_REASONING",
                content="PRIVATE_GUIDE_CONTENT",
                arguments='{"command":"UNEXECUTED_GUIDE_PROPOSAL"}',
            ),
            response("read_file", "a0", thinking=thought),
            response("edit_file", "g1"),
            response("edit_file", "a1", thinking=thought),
            response("submit_patch", "g2"),
            response("submit_patch", "a2", thinking=thought),
            response(None, "a3", thinking=thought, content="Original final answer. " * 20),
        ]
        raw = payloads[i]
        if s.binding == "current_proposal_v1" and i == 0:
            raw = response(
                "read_file",
                "g0",
                thinking="PRIVATE_GUIDE_REASONING",
                content="PRIVATE_GUIDE_CONTENT",
            )
        if s.failure == "bound_drift" and i == 1:
            raw = response("run_command", "a0", thinking=thought)
        if s.failure == "guide_prose" and i == 0:
            raw = response(None, "g0", content="Here is a suggested command, not an SDK call.")
        if s.failure == "zero_native" and i in [1, 3, 5, 6]:
            raw["choices"][0]["message"]["reasoning_content"] = ""
        if s.failure == "private_claim" and i == 1:
            raw["choices"][0]["message"]["reasoning_content"] = (
                "The source shows HiddenBehaviorError."
            )
        if s.failure == "usage":
            raw["usage"] = None
        if s.binding == "json_proposal_or_read_v1" and i < 6:
            actor = i % 2 == 1
            name = "edit_file" if i < 4 else "submit_patch"
            if i == 1:
                name = "read_file"
            frame = {"function": name, "arguments": {}}
            if actor:
                frame["operation"] = "read_public_source" if i == 1 else "execute_proposal"
            raw["choices"][0]["message"].pop("tool_calls", None)
            raw["choices"][0]["message"]["content"] = json.dumps(frame)
            raw["choices"][0]["finish_reason"] = "stop"
            if s.failure == "wire_prose" and i == 1:
                raw["choices"][0]["message"]["content"] = "I will read.\n" + json.dumps(frame)
            if s.failure == "wire_extra" and i == 1:
                frame["reasoning"] = "Unacceptable reconstructed reasoning."
                raw["choices"][0]["message"]["content"] = json.dumps(frame)
        return httpx.Response(200, json=raw)

    class Tokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
            if s.failure == "context":
                return [0] * 131073
            return [0] * (
                len(json.dumps(messages)) + int(kwargs.get("add_generation_prompt", False))
            )

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [0] * len(text)

    s.tokenizer = Tokenizer()
    s.sandbox = SimpleNamespace(exec=lambda *args: SimpleNamespace(exit_code=0, stdout=s.patch))
    monkeypatch.setattr(route, "context", make_context)
    monkeypatch.setattr(route, "instrument_tools", instrument)
    monkeypatch.setattr(
        route, "public_tool_declarations", lambda _: deepcopy(s.ledger.public_tools)
    )
    monkeypatch.setattr(
        ProviderCapture,
        "client",
        lambda self: CapturedClient(self, transport=httpx.MockTransport(respond)),
    )
    return s


def rollout(s: SimpleNamespace) -> dict[str, Any]:
    return asyncio.run(
        route.action_guidance_rollout(
            s.config,
            s.settings,
            s.sandbox,
            "existing-offline-sandbox",
            s.task,
            s.ledger.public_prefix[0]["content"],
            s.ledger.guide_policy,
            s.ledger.actor_policy,
            s.directory,
            s.tokenizer,
            s.tokenizer,
            teaching_hint=s.ledger.private_hint,
            action_binding=s.binding,
        )
    )


def audit(s: SimpleNamespace) -> dict[str, Any]:
    return route.audit_guided_action_generation(
        s.config,
        s.settings,
        s.task,
        s.ledger.public_prefix[0]["content"],
        s.ledger.guide_policy,
        s.ledger.actor_policy,
        s.ledger.private_hint,
        s.directory,
        s.tokenizer,
        s.tokenizer,
        action_binding=s.binding,
    )


def test_mocked_online_actor_executes_its_own_actions_once_with_every_provider_binding(
    mock_route: SimpleNamespace,
) -> None:
    s = mock_route
    summary = rollout(s)
    assert summary["error"] is None
    assert s.contexts == s.stopped == 1
    assert s.executed == ["read_file", "edit_file", "submit_patch"]
    assert len(s.requests) == 7
    assert "UNEXECUTED_GUIDE_PROPOSAL" in json.dumps(s.requests[1])
    assert all(
        marker not in json.dumps(s.requests[1])
        for marker in ["FULL_PRIVATE_REFERENCE", "PRIVATE_GUIDE_REASONING", "PRIVATE_GUIDE_CONTENT"]
    )
    assert "UNEXECUTED_GUIDE_PROPOSAL" not in json.dumps(s.requests[3:])
    proof = audit(s)
    assert proof["guide_calls"] == 3
    assert proof["actor_turns"] == 4
    assert proof["sdk_actions"] == 3
    assert proof["actor_completion_tokens"] == 40
    assert proof["private_guide_completion_tokens"] == 30
    assert not summary["accepted"]
    assert not proof["training_qualified"]


def test_json_mock_route_dispatches_actor_read_and_execution_not_private_guide(
    mock_route: SimpleNamespace,
) -> None:
    s = mock_route
    s.binding = "json_proposal_or_read_v1"
    summary = rollout(s)
    assert summary["error"] is None
    assert s.contexts == s.stopped == 1
    assert s.executed == ["read_file", "edit_file", "submit_patch"]
    assert len(s.requests) == 7
    assert all("response_format" in request for request in s.requests[:6])
    assert all("tools" not in request for request in s.requests)
    assert "response_format" not in s.requests[-1]
    proof = audit(s)
    assert proof["schema"] == "json_action_guidance_audit_v1"
    assert proof["sdk_actions"] == 3
    assert proof["actor_turns"] == 4
    assert proof["all_actor_fields_and_actual_actions_results_retained"] is False
    assert proof["native_reasoning_preserved_without_JSON_or_prose_reconstruction"]
    ledger = json.loads((s.directory / "private-action-guidance-ledger.json").read_bytes())
    guide, actor = ledger["events"][:2]
    assert guide["message"]["tool_calls"][0]["function"]["name"] == "edit_file"
    assert actor["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert "operation" in actor["response"]["choices"][0]["message"]["content"]
    assert "tool_calls" not in actor["response"]["choices"][0]["message"]
    assert not summary["accepted"]
    assert not summary["training_qualified"]


@pytest.mark.parametrize("failure", ["wire_prose", "wire_extra", "zero_native"])
def test_json_mock_failures_never_repair_wire_or_create_reasoning(
    mock_route: SimpleNamespace,
    failure: str,
) -> None:
    s = mock_route
    s.binding, s.failure = "json_proposal_or_read_v1", failure
    summary = rollout(s)
    assert summary["error"] is not None
    assert not summary["training_qualified"]
    if failure == "zero_native":
        assert "insufficient actual native reasoning" in summary["error"]
        assert s.executed == ["read_file", "edit_file", "submit_patch"]
    else:
        assert s.executed == []
        assert len(s.requests) == 2


@pytest.fixture
def bound_guided(guided: SimpleNamespace) -> SimpleNamespace:
    s = guided
    s.ledger = new_action_guidance(
        s.task,
        s.ledger.public_prefix[0]["content"],
        s.ledger.public_tools,
        s.ledger.private_hint,
        s.ledger.guide_policy,
        s.ledger.actor_policy,
        action_binding="current_proposal_v1",
    )
    return s


def test_bound_request_uses_one_strict_named_action_without_changing_public_tools(
    bound_guided: SimpleNamespace,
) -> None:
    s = bound_guided
    public = deepcopy(s.ledger.public_tools)
    first = guidance_request(s.config, s.settings, s.ledger)
    assert first["tool_choice"] == "required"
    assert all(t["function"]["strict"] for t in first["tools"])
    raw_args = '{ "command": "printf \\u03b1\\r\\n" }'
    generate(s, response("run_command", "guide-bound", arguments=raw_args))
    request = guidance_request(s.config, s.settings, s.ledger)
    assert request["tool_choice"] == {"type": "function", "function": {"name": "run_command"}}
    assert len(request["tools"]) == 1
    function = request["tools"][0]["function"]
    assert function["strict"]
    assert function["parameters"] == {
        "type": "object",
        "properties": {"command": {"enum": ["printf \u03b1\r\n"]}},
        "required": ["command"],
        "additionalProperties": False,
    }
    assert s.ledger.public_tools == public
    assert guidance_view(s.ledger).proposal == {"name": "run_command", "arguments": raw_args}
    assert len(guidance_view(s.ledger).messages) == 2


@pytest.mark.parametrize(
    ("proposed", "actual"),
    [
        ('{ "command": "check" }', '{"command":"check"}'),
        ('{"a":1,"b":false}', '{"b":false,"a":1}'),
        ('{"command":"\\u03b1\\r\\n"}', '{"command":"\u03b1\\r\\n"}'),
        ('{"x":[1,null,{"y":"ok"}]}', '{ "x": [1, null, {"y": "ok"}] }'),
    ],
)
def test_bound_actor_preserves_decoded_values_with_original_native_fields(
    bound_guided: SimpleNamespace, proposed: str, actual: str
) -> None:
    s = bound_guided
    generate(s, response("run_command", "g", arguments=proposed))
    payload = response(
        "run_command",
        "a",
        arguments=actual,
        thinking="Actual online diagnosis.",
        content="A check.",
    )
    before = deepcopy(payload)
    generate(s, payload)
    assert payload == before
    assert guidance_view(s.ledger).messages[-1]["reasoning_content"] == "Actual online diagnosis."
    assert s.ledger.events[-1].response == payload
    assert guidance_view(s.ledger).phase == "result"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("read_file", '{"x":1}'),
        ("run_command", '{"x":2}'),
        ("run_command", '{"x":1.0}'),
        ("run_command", '{"x":true}'),
        ("run_command", '{"x":"1"}'),
        ("run_command", '{"x":null}'),
        ("run_command", '{"x":1,"extra":0}'),
    ],
)
def test_bound_actor_cannot_replace_the_function_or_change_argument_types_values_or_keys(
    bound_guided: SimpleNamespace, name: str, arguments: str
) -> None:
    s = bound_guided
    generate(s, response("run_command", "g", arguments='{"x":1}'))
    before = s.ledger.model_dump()
    with pytest.raises(ValueError, match="differs from the current bound proposal"):
        generate(s, response(name, "a", arguments=arguments))
    assert s.ledger.model_dump() == before
    assert guidance_view(s.ledger).phase == "actor"


@pytest.mark.parametrize("arguments", ["{}", '{"command":1}', '{"command":"x","extra":0}'])
def test_bound_proposal_must_first_satisfy_the_original_sdk_argument_schema(arguments: str) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    with pytest.raises(ValueError, match="original SDK schema"):
        bound_action_tool(tools, {"name": "run_command", "arguments": arguments})


@pytest.mark.parametrize("reference", ["#/local", "https://unavailable.invalid/schema"])
def test_bound_schema_validation_has_no_reference_resolution_path(reference: str) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "parameters": {
                    "type": "object",
                    "$ref": reference,
                },
            },
        }
    ]
    with pytest.raises(ValueError, match="inline existing SDK"):
        bound_action_tool(tools, {"name": "run_command", "arguments": "{}"})


@pytest.mark.parametrize("change", ["name", "schema", "strict", "choice"])
def test_bound_private_wire_cannot_silently_relax_the_current_proposal(
    bound_guided: SimpleNamespace, change: str
) -> None:
    s = bound_guided
    generate(s, response("run_command", "g", arguments='{"command":"check"}'))
    request = guidance_request(s.config, s.settings, s.ledger)
    if change == "name":
        request["tools"][0]["function"]["name"] = "read_file"
    elif change == "schema":
        request["tools"][0]["function"]["parameters"] = {"type": "object"}
    elif change == "strict":
        request["tools"][0]["function"]["strict"] = False
    else:
        request["tool_choice"] = "auto"
    with pytest.raises(ValueError, match="exact task/prefix/proposal"):
        record_guidance_response(
            s.config,
            s.settings,
            s.ledger,
            request,
            response("run_command", "a", arguments='{"command":"check"}'),
        )


def test_mocked_bound_route_keeps_native_fields_final_and_independent_sdk_provider_audit(
    mock_route: SimpleNamespace,
) -> None:
    s = mock_route
    s.binding = "current_proposal_v1"
    result = rollout(s)
    assert result["error"] is None
    assert result["method"] == "bound_action_guidance_v1"
    assert s.executed == ["read_file", "edit_file", "submit_patch"]
    assert s.contexts == s.stopped == 1
    proof = audit(s)
    assert proof["every_actual_actor_call_matches_current_private_proposal"]
    assert proof["all_actor_fields_and_actual_actions_results_retained"]
    assert proof["actor_turns"] == 4
    assert proof["guide_calls"] == 3
    assert s.requests[0]["tool_choice"] == "required"
    assert s.requests[1]["tool_choice"]["function"]["name"] == "read_file"
    final = s.requests[-1]
    assert "Private prospective action suggestion" not in final["messages"][0]["content"]
    assert not final.get("tools")
    assert not proof["training_qualified"]


@pytest.mark.parametrize("failure", ["bound_drift", "guide_prose", "zero_native"])
def test_mocked_bound_route_never_dispatches_a_changed_call_or_repairs_missing_thinking(
    mock_route: SimpleNamespace, failure: str
) -> None:
    s = mock_route
    s.binding, s.failure = "current_proposal_v1", failure
    result = rollout(s)
    assert result["error"]
    assert not result["training_qualified"]
    assert s.contexts == s.stopped == 1
    if failure != "zero_native":
        assert s.executed == []
        assert len(s.requests) == (2 if failure == "bound_drift" else 1)
    else:
        assert s.executed == ["read_file", "edit_file", "submit_patch"]


@pytest.mark.parametrize("failure", ["zero_native", "private_claim", "usage", "context"])
def test_mocked_route_refuses_missing_native_reasoning_private_proof_and_uncosted_context_failures(
    mock_route: SimpleNamespace, failure: str
) -> None:
    s = mock_route
    s.failure = failure
    summary = rollout(s)
    assert summary["error"]
    assert not summary["training_qualified"]
    assert s.contexts == s.stopped == 1
    if failure == "zero_native":
        assert "insufficient actual native reasoning" in summary["error"]
        assert s.executed == ["read_file", "edit_file", "submit_patch"]
        assert summary["provider"]["n_calls"] == 7
    else:
        assert not s.executed
    with pytest.raises(ValueError, match="incomplete or failed"):
        audit(s)


@pytest.mark.parametrize("tamper", ["sdk", "messages", "provider_ids"])
def test_independent_mock_route_audit_refuses_provider_sdk_or_projection_tampering(
    mock_route: SimpleNamespace, tamper: str
) -> None:
    s = mock_route
    assert rollout(s)["error"] is None
    if tamper == "sdk":
        p = s.directory / "tools.jsonl"
        rows = list(map(json.loads, p.read_text().splitlines()))
        rows[0]["result"]["stdout"] = "INVENTED_OBSERVATION"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif tamper == "messages":
        p = s.directory / "messages.json"
        rows = json.loads(p.read_text())
        rows[2]["reasoning_content"] = "RECONSTRUCTED_THOUGHT"
        p.write_text(json.dumps(rows))
    else:
        p = s.directory / "provider.jsonl.gz"
        with gzip.open(p, "rt") as stream:
            rows = list(map(json.loads, stream))
        rows[1]["response"]["id"] = rows[0]["response"]["id"]
        with gzip.open(p, "wt") as stream:
            for r in rows:
                stream.write(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match=r"SDK ledger|public history|provider response IDs"):
        audit(s)


def test_task_reference_or_original_request_binding_cannot_be_replaced(
    guided: SimpleNamespace,
) -> None:
    s = guided
    for hint, message in [
        (s.ledger.private_hint.model_copy(update={"instance_id": "other"}), "different task"),
        (
            s.ledger.private_hint.model_copy(update={"production_reference": "REPLACED"}),
            "reference bytes",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            new_action_guidance(s.task, "policy", s.ledger.public_tools, hint, "guide", "actor")
    generate(s, response("read_file", "guide"))
    request = guidance_request(s.config, s.settings, s.ledger)
    request["messages"][0]["content"] += "\nUNBOUND_CURRENT_HINT"
    with pytest.raises(ValueError, match="exact task/prefix/proposal"):
        record_guidance_response(
            s.config, s.settings, s.ledger, request, response("read_file", "actor")
        )
