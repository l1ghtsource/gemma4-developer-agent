import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.teaching_handoff import (
    HandoffLedger,
    HandoffSourceMethod,
    audit_handoff_requests,
    handoff_request,
    handoff_view,
    new_handoff,
    record_handoff_response,
    record_handoff_result,
)
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


@pytest.fixture
def setup() -> SimpleNamespace:
    task = {
        "instance_id": "new-handoff",
        "repo": "toy/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Keep the requested behavior.",
    }
    hint = ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256="b" * 64,
        production_reference="PRIVATE_REFERENCE_PAYLOAD",
    )
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
        for name in ["read_file", "run_command", "submit_patch"]
    ]
    return SimpleNamespace(
        config=CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
        settings=NaturalSettings(teaching_mode="reference_solution", response_tokens=8192),
        ledger=new_handoff(task, "Original public policy.", tools, hint, "PRIVATE_BUILDER_POLICY"),
        task=task,
    )


def response(
    name: str | None = "read_file",
    *,
    identifier: str = "one",
    used: int = 10,
    content: str = "PRIVATE_BUILDER_CONTENT",
    thinking: str = "PRIVATE_BUILDER_THINKING\r\nOriginal bytes.",
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "reasoning_content": thinking,
    }
    if name:
        message["tool_calls"] = [
            {
                "type": "function",
                "id": identifier,
                "function": {"name": name, "arguments": '{"filepath":"module.py"}'},
            }
        ]
    return {
        "choices": [{"finish_reason": "tool_calls" if name else "stop", "message": message}],
        "usage": {"prompt_tokens": 50, "completion_tokens": used},
    }


def generate(s: SimpleNamespace, payload: dict[str, Any]) -> HandoffLedger:
    s.ledger = record_handoff_response(
        s.config, s.settings, s.ledger, handoff_request(s.config, s.settings, s.ledger), payload
    )
    return s.ledger


def observe(s: SimpleNamespace, text: str = "ACTUAL_SDK_OBSERVATION") -> None:
    call = handoff_view(s.ledger).pending_call
    assert call is not None
    s.ledger = record_handoff_result(
        s.ledger,
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": text,
        },
    )


def transition(s: SimpleNamespace) -> None:
    generate(s, response())
    observe(s)
    generate(s, response(None, content=' {"operation": "handoff_to_public"}\n'))


def finish(s: SimpleNamespace) -> None:
    generate(
        s,
        response(
            "run_command",
            identifier="public-check",
            content="I will check this change.",
            thinking="New actual public diagnosis.",
        ),
    )
    observe(s, "ACTUAL_PUBLIC_CHECK")
    generate(
        s,
        response(
            "submit_patch",
            identifier="submit",
            content="",
            thinking="The check supports this patch.",
        ),
    )
    observe(s, "ACTUAL_SUBMISSION")
    generate(
        s, response(None, content="Actual final answer.", thinking="The observed check passed.")
    )


def test_public_actor_sees_exact_projected_actions_and_results_without_private_text(
    setup: SimpleNamespace,
) -> None:
    original = setup.ledger.model_dump()
    first = handoff_request(setup.config, setup.settings, setup.ledger)
    assert "PRIVATE_REFERENCE_PAYLOAD" in json.dumps(first)
    assert "PRIVATE_BUILDER_POLICY" in json.dumps(first)
    assert {tool["function"]["name"] for tool in first["tools"]} == {"read_file", "run_command"}
    transition(setup)
    view = handoff_view(setup.ledger)
    request = handoff_request(setup.config, setup.settings, setup.ledger)
    assert request["messages"] == view.messages
    assert "PRIVATE_" not in json.dumps(request)
    assert "handoff_to_public" not in json.dumps(request)
    assert view.messages[2]["content"] == ""
    assert "reasoning_content" not in view.messages[2]
    assert view.messages[2]["tool_calls"] == setup.ledger.events[0].message["tool_calls"]
    assert view.messages[3] == setup.ledger.events[1].message
    assert setup.ledger.events[0].message["reasoning_content"].endswith("\r\nOriginal bytes.")
    assert view.private_builder_messages[2]["content"] == "PRIVATE_BUILDER_CONTENT"
    assert original["events"] == []
    finish(setup)
    proof = audit_handoff_requests(setup.config, setup.settings, setup.ledger)
    assert proof["model_turns"] == 5
    assert proof["sdk_actions"] == 3
    assert proof["public_model_message_indices"] == [4, 6, 8]
    assert proof["source_completion_tokens"] == 50
    assert proof["private_builder_completion_tokens"] == 20
    assert not proof["training_qualified"]
    assert handoff_view(setup.ledger).messages[-1]["content"] == "Actual final answer."


def test_builder_submit_is_refused_before_dispatch_even_if_model_calls_it(
    setup: SimpleNamespace,
) -> None:
    before = setup.ledger.model_dump()
    with pytest.raises(ValueError, match="Unknown public tool"):
        generate(setup, response("submit_patch"))
    assert setup.ledger.model_dump() == before


@pytest.mark.parametrize(
    "content",
    [
        "handoff_to_public",
        '{"operation":"run"}',
        '{"operation":"handoff_to_public","path":"/tmp/x"}',
        '{"operation":"handoff_to_public","operation":"handoff_to_public"}',
        '["handoff_to_public"]',
        "",
        "{}",
    ],
)
def test_private_control_has_one_closed_operation_and_no_fallback(
    setup: SimpleNamespace, content: str
) -> None:
    generate(setup, response())
    observe(setup)
    with pytest.raises(ValueError, match=r"control|JSON|Expecting|response|tool"):
        generate(setup, response(None, content=content))
    assert handoff_view(setup.ledger).phase == "builder"


def test_handoff_is_not_allowed_before_construction_or_with_pending_result(
    setup: SimpleNamespace,
) -> None:
    with pytest.raises(ValueError, match="construction"):
        generate(setup, response(None, content='{"operation":"handoff_to_public"}'))
    generate(setup, response())
    with pytest.raises(ValueError, match="before a result"):
        handoff_request(setup.config, setup.settings, setup.ledger)
    with pytest.raises(ValueError, match="pending SDK result"):
        record_handoff_result(
            setup.ledger,
            {
                "role": "tool",
                "tool_call_id": "other",
                "name": "read_file",
                "content": "WRONG_OBSERVATION",
            },
        )


def test_public_control_cannot_repeat_and_no_final_or_tool_after_submission(
    setup: SimpleNamespace,
) -> None:
    transition(setup)
    with pytest.raises(ValueError, match="one actual tool"):
        generate(setup, response(None, content='{"operation":"handoff_to_public"}'))
    finish(setup)
    with pytest.raises(ValueError, match="after completion"):
        generate(setup, response("read_file", identifier="late"))
    altered = deepcopy(setup.ledger.model_dump())
    altered["events"].append(altered["events"][-1])
    with pytest.raises(ValueError, match="follows the real final"):
        handoff_view(HandoffLedger.model_validate(altered))


def test_public_actor_cannot_finish_without_actual_submit_result(setup: SimpleNamespace) -> None:
    transition(setup)
    with pytest.raises(ValueError, match="one actual tool"):
        generate(setup, response(None, content="Done."))
    generate(setup, response("submit_patch", identifier="submit"))
    with pytest.raises(ValueError, match="before a result"):
        generate(setup, response(None, content="Done."))
    observe(setup)
    with pytest.raises(ValueError, match="Post-submission"):
        generate(setup, response("read_file", identifier="late"))


@pytest.mark.parametrize(
    "field",
    ["PRIVATE_REFERENCE_PAYLOAD", "PRIVATE_BUILDER_THINKING", "FUTURE_RESULT", "CRITIC_LABEL"],
)
def test_public_request_with_injected_extra_context_is_refused(
    setup: SimpleNamespace, field: str
) -> None:
    transition(setup)
    request = handoff_request(setup.config, setup.settings, setup.ledger)
    request["messages"].append({"role": "user", "content": field})
    with pytest.raises(ValueError, match="private or future context"):
        record_handoff_response(
            setup.config,
            setup.settings,
            setup.ledger,
            request,
            response("run_command", identifier="public"),
        )


def test_duplicate_tool_ids_and_changed_response_or_observation_bindings_are_refused(
    setup: SimpleNamespace,
) -> None:
    transition(setup)
    with pytest.raises(ValueError, match="reuses a tool"):
        generate(setup, response("read_file", identifier="one"))
    finish(setup)
    altered = setup.ledger.model_copy(deep=True)
    altered.events[0].message["content"] = "REWRITTEN_PRIVATE_TEXT"
    with pytest.raises(ValueError, match="original provider response"):
        handoff_view(altered)
    altered = setup.ledger.model_copy(deep=True)
    assert altered.events[0].request is not None
    altered.events[0].request["messages"][0]["content"] += "UNDECLARED_INSTRUCTION"
    with pytest.raises(ValueError, match="changed, private or future"):
        audit_handoff_requests(setup.config, setup.settings, altered)


@pytest.mark.parametrize("used", [None, True, -1, 0, "12"])
def test_missing_or_invalid_actual_usage_never_becomes_a_complete_path(
    setup: SimpleNamespace, used: Any
) -> None:
    payload = response()
    payload["usage"]["completion_tokens"] = used
    with pytest.raises(ValueError, match=r"usage|completion tokens"):
        generate(setup, payload)


def test_private_completion_counts_against_reserve_and_combined_exact_boundary(
    setup: SimpleNamespace,
) -> None:
    assert handoff_request(setup.config, setup.settings, setup.ledger)["max_tokens"] == 6144
    generate(setup, response(used=6000))
    observe(setup)
    assert handoff_request(setup.config, setup.settings, setup.ledger)["max_tokens"] == 144
    with pytest.raises(ValueError, match="response ceiling"):
        generate(setup, response(None, used=145, content='{"operation":"handoff_to_public"}'))
    generate(setup, response(None, used=144, content='{"operation":"handoff_to_public"}'))
    assert handoff_request(setup.config, setup.settings, setup.ledger)["max_tokens"] == 2048
    generate(setup, response("run_command", identifier="check", used=2000))
    observe(setup)
    generate(setup, response("submit_patch", identifier="submit", used=24))
    observe(setup)
    generate(setup, response(None, content="Done.", used=24))
    assert (
        audit_handoff_requests(setup.config, setup.settings, setup.ledger)[
            "source_completion_tokens"
        ]
        == 8192
    )


def test_no_transition_is_inferred_when_builder_consumes_its_entire_budget(
    setup: SimpleNamespace,
) -> None:
    generate(setup, response(used=6144))
    observe(setup)
    assert handoff_view(setup.ledger).phase == "builder"
    with pytest.raises(ValueError, match="no completion budget"):
        handoff_request(setup.config, setup.settings, setup.ledger)
    with pytest.raises(ValueError, match="completed public continuation"):
        audit_handoff_requests(setup.config, setup.settings, setup.ledger)


def test_builder_action_ceiling_keeps_only_explicit_control_available(
    setup: SimpleNamespace,
) -> None:
    for index in range(40):
        generate(setup, response(identifier=f"builder-{index}"))
        observe(setup)
    request = handoff_request(setup.config, setup.settings, setup.ledger)
    assert "tools" not in request
    with pytest.raises(ValueError, match="action budget"):
        generate(setup, response(identifier="extra"))
    generate(setup, response(None, content='{"operation":"handoff_to_public"}'))
    assert handoff_view(setup.ledger).phase == "public"


def test_total_turn_ceiling_includes_control_and_final(setup: SimpleNamespace) -> None:
    transition(setup)
    for index in range(57):
        generate(setup, response(identifier=f"public-{index}"))
        observe(setup)
    generate(setup, response("submit_patch", identifier="submit"))
    observe(setup)
    assert handoff_view(setup.ledger).turns == 60
    with pytest.raises(ValueError, match="after completion"):
        generate(setup, response(None, content="No room for final."))
    with pytest.raises(ValueError, match="completed public continuation"):
        audit_handoff_requests(setup.config, setup.settings, setup.ledger)


@pytest.mark.parametrize("mutation", ["length", "role", "two_choices", "unknown_tool"])
def test_invalid_provider_response_never_creates_a_handoff(
    setup: SimpleNamespace, mutation: str
) -> None:
    payload = response()
    if mutation == "length":
        payload["choices"][0]["finish_reason"] = "length"
    elif mutation == "role":
        payload["choices"][0]["message"]["role"] = "user"
    elif mutation == "two_choices":
        payload["choices"].append(deepcopy(payload["choices"][0]))
    else:
        payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "callback"
    with pytest.raises(ValueError, match=r"response|tool"):
        generate(setup, payload)
    assert not setup.ledger.events


def test_self_consistent_invented_data_passes_consistency_without_origin_or_quality_claim(
    setup: SimpleNamespace,
) -> None:
    transition(setup)
    finish(setup)
    proof = audit_handoff_requests(setup.config, setup.settings, setup.ledger)
    assert proof["data_consistency_not_origin_or_semantic_authentication"]
    assert proof["fresh_execution_replay_quality_mask_stop_and_student_budget_audits_required"]
    assert not proof["training_qualified"]


@pytest.fixture
def rollout_route(
    setup: SimpleNamespace, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    import httpx

    from gemma4_agent.trajectories import teaching_handoff_rollout as route
    from gemma4_agent.trajectories.contracts import StudentLimits
    from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture

    setup.config = setup.config.model_copy(update={"student": StudentLimits(tool_calls=60)})
    setup.directory = tmp_path / "handoff"
    setup.requests = []
    setup.executed = []
    setup.stopped = 0
    setup.contexts = 0
    setup.failure = None
    setup.patch = "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-return 1\n+return 2\n"
    setup.ctx = SimpleNamespace(patch_submitted=False, submitted_patch=None)

    def stop() -> None:
        setup.stopped += 1

    setup.ctx.stop_agent_session = stop

    def make_context(*args: Any, **kwargs: Any) -> SimpleNamespace:
        setup.contexts += 1
        return setup.ctx

    def instrument(ctx: Any, directory: Any, **kwargs: Any) -> dict[str, Any]:
        def execute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            setup.executed.append(name)
            if name == "submit_patch":
                ctx.patch_submitted = True
                ctx.submitted_patch = setup.patch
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
            name: (lambda name=name, **arguments: execute(name, arguments))
            for name in [tool["function"]["name"] for tool in setup.ledger.public_tools]
        }

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        index = len(setup.requests)
        setup.requests.append(body)
        payloads = [
            response(),
            response(None, content='{"operation":"handoff_to_public"}'),
            response(
                "run_command",
                identifier="check",
                thinking="Genuine fixture public diagnosis from the shown source. I will execute the issue-derived check now.",
                content="",
            ),
            response(
                "submit_patch",
                identifier="submit",
                content="",
                thinking="The actual check supports this source change.",
            ),
            response(
                None,
                content="Final result grounded in the actual check.",
                thinking="The behavior check completed.",
            ),
        ]
        payload = getattr(setup, "payloads", payloads)[index]
        if setup.failure == "builder_submit":
            payload = response("submit_patch")
        if setup.failure == "control" and index == 1:
            payload = response(None, content='{"operation":"retry_later"}')
        if setup.failure == "usage":
            payload["usage"] = None
        return httpx.Response(200, json=payload)

    class Tokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
            if setup.failure == "context":
                return [0] * 131073
            return [0] * (
                len(json.dumps(messages)) + int(kwargs.get("add_generation_prompt", False))
            )

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [0] * len(text)

    setup.tokenizer = Tokenizer()
    setup.sandbox = SimpleNamespace(
        exec=lambda *args: SimpleNamespace(exit_code=0, stdout=setup.patch)
    )
    monkeypatch.setattr(route, "context", make_context)
    monkeypatch.setattr(route, "instrument_tools", instrument)
    monkeypatch.setattr(
        route, "public_tool_declarations", lambda _: deepcopy(setup.ledger.public_tools)
    )
    monkeypatch.setattr(
        ProviderCapture,
        "client",
        lambda self: CapturedClient(self, transport=httpx.MockTransport(respond)),
    )
    return setup


def run_rollout(
    s: SimpleNamespace, method: HandoffSourceMethod = "online_handoff_v1"
) -> dict[str, Any]:
    import asyncio

    from gemma4_agent.trajectories.teaching_handoff_rollout import handoff_rollout

    return asyncio.run(
        handoff_rollout(
            s.config,
            s.settings,
            s.sandbox,
            "existing-offline-sandbox",
            s.task,
            s.ledger.public_prefix[0]["content"],
            s.ledger.builder_policy,
            s.directory,
            s.tokenizer,
            s.tokenizer,
            teaching_hint=s.ledger.private_hint,
            method=method,
        )
    )


def test_actual_rollout_route_uses_one_sdk_context_and_captures_distinct_phase_requests(
    rollout_route: SimpleNamespace,
) -> None:
    from gemma4_agent.trajectories.teaching_handoff_rollout import audit_handoff_generation

    s = rollout_route
    summary = run_rollout(s)
    assert summary["error"] is None
    assert summary["complete_handoff"]
    assert not summary["training_qualified"]
    assert s.contexts == 1
    assert s.stopped == 1
    assert s.executed == ["read_file", "run_command", "submit_patch"]
    assert len(s.requests) == 5
    assert "PRIVATE_REFERENCE_PAYLOAD" in json.dumps(s.requests[1])
    assert "PRIVATE_BUILDER_THINKING" in json.dumps(s.requests[1])
    assert "PRIVATE_" not in json.dumps(s.requests[2:])
    assert "handoff_to_public" not in json.dumps(s.requests[2:])
    proof = audit_handoff_generation(
        s.config,
        s.settings,
        s.task,
        s.ledger.public_prefix[0]["content"],
        s.ledger.builder_policy,
        s.ledger.private_hint,
        s.directory,
        s.tokenizer,
        s.tokenizer,
    )
    assert proof["model_turns"] == 5
    assert proof["builder_sdk_actions"] == 1
    assert summary["provider"]["n_requests"] == 5
    assert summary["provider"]["usage_complete"]
    messages = json.loads((s.directory / "messages.json").read_bytes())
    assert messages[-1]["content"] == "Final result grounded in the actual check."
    assert "PRIVATE_" not in json.dumps(messages)


def construction_route(s: SimpleNamespace) -> None:
    tools = [
        *s.ledger.public_tools,
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}},
    ]
    s.ledger = new_handoff(
        s.task,
        s.ledger.public_prefix[0]["content"],
        tools,
        s.ledger.private_hint,
        s.ledger.builder_policy,
        method="online_handoff_v2",
    )
    control = response("handoff_to_public", identifier="private-control")
    control["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{}"
    s.payloads = [
        response("edit_file"),
        control,
        response(
            "run_command",
            identifier="public-check",
            thinking="New public diagnosis and a real issue-derived check. " * 3,
            content="",
        ),
        response(
            "submit_patch",
            identifier="submit",
            thinking="The shown behavior supports the change.",
            content="",
        ),
        response(None, content="Grounded final.", thinking="The public check completed."),
    ]


def test_typed_construction_route_never_dispatches_control_and_audits_exact_public_requests(
    rollout_route: SimpleNamespace,
) -> None:
    from gemma4_agent.trajectories.teaching_handoff_rollout import audit_handoff_generation

    s = rollout_route
    construction_route(s)
    summary = run_rollout(s, "online_handoff_v2")
    assert summary["error"] is None
    assert summary["complete_handoff"]
    assert summary["method"] == "online_teaching_handoff_v2"
    assert s.contexts == 1
    assert s.stopped == 1
    assert s.executed == ["edit_file", "run_command", "submit_patch"]
    assert "run_command" not in {t["function"]["name"] for t in s.requests[0]["tools"]}
    assert "handoff_to_public" not in json.dumps(s.requests[2:])
    assert "PRIVATE_" not in json.dumps(s.requests[2:])
    args = (
        s.config,
        s.settings,
        s.task,
        s.ledger.public_prefix[0]["content"],
        s.ledger.builder_policy,
        s.ledger.private_hint,
        s.directory,
        s.tokenizer,
        s.tokenizer,
    )
    with pytest.raises(ValueError, match="tools changed"):
        audit_handoff_generation(*args)
    proof = audit_handoff_generation(*args, method="online_handoff_v2")
    assert proof["builder_sdk_actions"] == 1
    assert proof["model_turns"] == 5
    assert len((s.directory / "tools.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("failure", ["builder_command", "zero_public_thinking"])
def test_construction_route_refuses_prohibited_execution_or_empty_public_thinking(
    rollout_route: SimpleNamespace, failure: str
) -> None:
    s = rollout_route
    construction_route(s)
    if failure == "builder_command":
        s.payloads[0] = response("run_command")
    else:
        for payload in s.payloads[2:]:
            payload["choices"][0]["message"].pop("reasoning_content", None)
    summary = run_rollout(s, "online_handoff_v2")
    assert summary["error"]
    assert not summary["training_qualified"]
    if failure == "builder_command":
        assert s.executed == []
        assert not summary["complete_handoff"]
    else:
        assert "insufficient actual native reasoning" in summary["error"]
        assert s.executed == ["edit_file", "run_command", "submit_patch"]


@pytest.mark.parametrize(
    ("failure", "requests", "executed"),
    [
        ("builder_submit", 1, []),
        ("control", 2, ["read_file"]),
        ("usage", 1, []),
        ("context", 0, []),
    ],
)
def test_failed_rollout_preserves_calls_without_dispatch_fallback_or_context_leak(
    rollout_route: SimpleNamespace, failure: str, requests: int, executed: list[str]
) -> None:
    s = rollout_route
    s.failure = failure
    summary = run_rollout(s)
    assert summary["error"]
    assert not summary["complete_handoff"]
    assert not summary["accepted"]
    assert s.executed == executed
    assert len(s.requests) == requests
    assert summary["provider"]["n_requests"] == requests
    assert s.contexts == 1
    assert s.stopped == 1
    assert not json.loads((s.directory / "solve.json").read_bytes())["training_qualified"]


def run_joint(s: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    import asyncio

    from gemma4_agent.trajectories import natural
    from gemma4_agent.trajectories import teaching_handoff_rollout as route

    for name in ["context", "instrument_tools", "public_tool_declarations"]:
        monkeypatch.setattr(natural, name, getattr(route, name))
    return asyncio.run(
        natural.public_rollout(
            s.config,
            s.settings,
            s.sandbox,
            "same-offline-runtime",
            s.task,
            s.ledger.public_prefix[0]["content"],
            s.directory,
            s.tokenizer,
            teaching_hint=s.ledger.private_hint,
            source_completion_limit=8192,
        )
    )


def test_joint_control_uses_same_actual_source_cap_and_accounts_final_tokens(
    rollout_route: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.trajectories.natural import check_generation_lineage

    s = rollout_route
    s.payloads = [
        response(used=8000),
        response("submit_patch", identifier="submit", used=100),
        response(None, content="Actual final answer.", used=92),
    ]
    summary = run_joint(s, monkeypatch)
    assert summary["error"] is None
    assert [request["max_tokens"] for request in s.requests] == [8192, 192, 92]
    assert s.executed == ["read_file", "submit_patch"]
    messages = json.loads((s.directory / "messages.json").read_bytes())
    check_generation_lineage(
        s.directory,
        messages,
        s.ledger.public_tools,
        s.ledger.public_prefix[0]["content"],
        s.task,
        s.settings,
        config=s.config,
        teaching_hint=s.ledger.private_hint,
        source_completion_limit=8192,
    )


@pytest.mark.parametrize("failure", ["overshoot", "no_final_room", "usage"])
def test_joint_source_cap_retains_invalid_partial_costs_and_never_invents_final(
    rollout_route: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    s = rollout_route
    if failure == "overshoot":
        s.payloads = [response(used=8193)]
    elif failure == "no_final_room":
        s.payloads = [response(used=8000), response("submit_patch", identifier="submit", used=192)]
    else:
        s.failure = "usage"
    summary = run_joint(s, monkeypatch)
    assert summary["error"]
    assert summary["provider"]["n_requests"] == (2 if failure == "no_final_room" else 1)
    assert s.executed == (["read_file", "submit_patch"] if failure == "no_final_room" else [])
    assert s.stopped == 1
    messages = json.loads((s.directory / "messages.json").read_bytes())
    assert not any(
        message.get("role") == "assistant" and not message.get("tool_calls") for message in messages
    )


@pytest.mark.parametrize(
    "arguments",
    [
        '{"nested":{"items":[1,null,true]},"text":"line\\r\\nnext"}',
        {"nested": {"items": [1, None, True]}, "text": "line\r\nnext"},
    ],
)
def test_glm_context_counting_parses_only_its_copy_without_changing_http_history(
    setup: SimpleNamespace, arguments: Any
) -> None:
    from gemma4_agent.trajectories.teaching_handoff_rollout import check_handoff_request_room

    s = setup
    transition(s)
    request = handoff_request(s.config, s.settings, s.ledger)
    request["messages"][2]["tool_calls"][0]["function"]["arguments"] = arguments
    original = deepcopy(request)
    observed = []

    def count_teacher(messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        observed.append(deepcopy(messages))
        for message in messages:
            for call in message.get("tool_calls", []):
                assert isinstance(call["function"]["arguments"], dict)
        return [0] * 100

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: [0] * len(json.dumps(messages))
    )
    check_handoff_request_room(
        s.config,
        s.ledger,
        request,
        tokenizer,
        SimpleNamespace(apply_chat_template=count_teacher),
        0,
    )
    assert request == original
    assert observed[0][2]["tool_calls"][0]["function"]["arguments"] == {
        "nested": {"items": [1, None, True]},
        "text": "line\r\nnext",
    }
    assert observed[0][3] == request["messages"][3]


@pytest.mark.parametrize(
    "arguments", ["[]", "null", "true", "42", '"plain string"', "invalid JSON"]
)
def test_glm_counter_refuses_nonobject_arguments_without_server_fallback(
    setup: SimpleNamespace, arguments: str
) -> None:
    from gemma4_agent.trajectories.teaching_handoff_rollout import check_handoff_request_room

    s = setup
    transition(s)
    request = handoff_request(s.config, s.settings, s.ledger)
    request["messages"][2]["tool_calls"][0]["function"]["arguments"] = arguments
    original = deepcopy(request)
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: [0] * len(json.dumps(messages))
    )
    with pytest.raises(ValueError, match=r"object tool arguments|Expecting"):
        check_handoff_request_room(s.config, s.ledger, request, tokenizer, tokenizer, 0)
    assert request == original
