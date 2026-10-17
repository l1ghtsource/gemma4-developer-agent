import asyncio
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits
from gemma4_agent.trajectories.natural import NaturalSettings, normalize_response
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture
from gemma4_agent.trajectories.public_curation import (
    PublicCurationLedger,
    audit_curation_requests,
    curation_request,
    curation_view,
    new_public_curation,
    record_curation_response,
    record_curation_result,
)
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


@pytest.fixture
def setup() -> SimpleNamespace:
    task = {
        "instance_id": "new-public-curation",
        "repo": "toy/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Keep the requested public behavior.",
    }
    private = "PRIVATE_REFERENCE_CONTENT"
    hint = ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(private.encode()).hexdigest(),
        production_reference=private,
    )
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
        for name in ["read_file", "run_command", "submit_patch"]
    ]
    return SimpleNamespace(
        task=task,
        hint=hint,
        policy="Original public policy.",
        selector="PRIVATE_SELECTOR_POLICY",
        tools=tools,
        config=CollectionConfig(
            docker_host="unused", gemma_tokenizer="unused", student=StudentLimits(tool_calls=60)
        ),
        settings=NaturalSettings(response_tokens=8192, minimum_reasoning_characters=0),
        ledger=new_public_curation(
            task, "Original public policy.", tools, hint, "PRIVATE_SELECTOR_POLICY"
        ),
        serial=0,
    )


def response(
    identifier: str,
    name: str | None = "read_file",
    *,
    content: str = "Original public commentary.",
    thinking: str = "Original native reasoning\r\nwith preserved Unicode: λ and actual public diagnosis.",
    used: int = 10,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, "reasoning": thinking}
    if name:
        message["tool_calls"] = [
            {
                "id": identifier,
                "type": "function",
                "function": {"name": name, "arguments": '{"filepath":"module.py"}'},
            }
        ]
    return {
        "id": "provider-" + identifier,
        "choices": [{"finish_reason": "tool_calls" if name else "stop", "message": message}],
        "usage": {"prompt_tokens": 50, "completion_tokens": used},
    }


def generate(s: SimpleNamespace, payload: dict[str, Any]) -> None:
    s.ledger = record_curation_response(
        s.config, s.settings, s.ledger, curation_request(s.config, s.settings, s.ledger), payload
    )


def pair(s: SimpleNamespace, name: str = "read_file", used: int = 10) -> None:
    s.serial += 1
    generate(s, response(f"{s.serial}-left", name, used=used))
    generate(s, response(f"{s.serial}-right", name, used=used))


def select(s: SimpleNamespace, choice: str = "candidate_1") -> None:
    generate(s, response(f"select-{s.serial}", None, content=json.dumps({"choice": choice})))


def observe(s: SimpleNamespace, content: str = "ACTUAL_RESULT") -> None:
    call = curation_view(s.ledger).pending_call
    assert call is not None
    s.ledger = record_curation_result(
        s.ledger,
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": content,
        },
    )


def finish(s: SimpleNamespace) -> None:
    pair(s, "submit_patch")
    select(s)
    observe(s)
    generate(s, response("final", None, content="Real public final answer."))


def test_same_public_prefix_for_both_candidates_and_next_request_keeps_only_selected_pair(
    setup: SimpleNamespace,
) -> None:
    s = setup
    original = s.ledger.model_dump()
    first = curation_request(s.config, s.settings, s.ledger)
    payload = response("left", content="REJECTED_CONTENT", thinking="REJECTED_THINKING")
    generate(s, payload)
    second = curation_request(s.config, s.settings, s.ledger)
    assert first["messages"] == second["messages"] == s.ledger.public_prefix
    assert "PRIVATE_" not in json.dumps(second)
    assert "REJECTED_" not in json.dumps(second)
    chosen = response("right", "run_command")
    generate(s, chosen)
    assert curation_view(s.ledger).messages == first["messages"]
    selector = curation_request(s.config, s.settings, s.ledger)
    assert "PRIVATE_REFERENCE_CONTENT" in json.dumps(selector)
    assert "REJECTED_THINKING" in json.dumps(selector)
    assert "tools" not in selector
    assert "tool_choice" not in selector
    select(s)
    view = curation_view(s.ledger)
    assert view.messages[-1] == normalize_response(
        chosen, {"read_file", "run_command", "submit_patch"}, final=False, minimum_reasoning=0
    )
    assert view.messages[-1]["reasoning_content"].endswith("actual public diagnosis.")
    with pytest.raises(ValueError, match="No model call"):
        curation_request(s.config, s.settings, s.ledger)
    observe(s)
    following = curation_request(s.config, s.settings, s.ledger)
    assert following["messages"] == curation_view(s.ledger).messages
    assert "PRIVATE_" not in json.dumps(following)
    assert "REJECTED_" not in json.dumps(following)
    assert original["events"] == []
    assert s.ledger.events[0].response == payload
    finish(s)
    proof = audit_curation_requests(s.config, s.settings, s.ledger)
    assert proof["complete"]
    assert proof["sdk_actions"] == 2
    assert proof["selected_turns"] == 3
    assert proof["selected_completion_tokens"] == 30
    assert proof["actor_factory_completion_tokens"] == 50
    assert proof["selector_completion_tokens"] == 20
    assert not proof["authenticated_origin_or_semantic_truth"]
    assert not proof["training_qualified"]


@pytest.mark.parametrize(
    "content",
    [
        '{"choice":"candidate_2"}',
        '{"choice":"candidate_0","arguments":{}}',
        '{"choice":"candidate_0","choice":"candidate_1"}',
        'Explanation\n{"choice":"candidate_0"}',
        '[{"choice":"candidate_0"}]',
        '{"choice":0}',
    ],
)
def test_selector_cannot_rewrite_or_extract_a_choice(setup: SimpleNamespace, content: str) -> None:
    pair(setup)
    before = setup.ledger.model_dump()
    with pytest.raises(ValueError, match=r"Selector|Expecting"):
        generate(setup, response("bad-selection", None, content=content))
    assert setup.ledger.model_dump() == before


def test_reject_all_is_terminal_without_dispatch_fallback_or_actor_feedback(
    setup: SimpleNamespace,
) -> None:
    pair(setup)
    select(setup, "reject_all")
    assert curation_view(setup.ledger).phase == "rejected"
    assert curation_view(setup.ledger).messages == setup.ledger.public_prefix
    with pytest.raises(ValueError, match="No model call"):
        curation_request(setup.config, setup.settings, setup.ledger)
    assert not audit_curation_requests(setup.config, setup.settings, setup.ledger)["complete"]


@pytest.mark.parametrize("change", ["private_context", "tools", "sampling", "max_tokens"])
def test_changed_actor_request_is_refused_before_any_response_is_retained(
    setup: SimpleNamespace, change: str
) -> None:
    request = curation_request(setup.config, setup.settings, setup.ledger)
    if change == "private_context":
        request["messages"].append({"role": "system", "content": setup.hint.production_reference})
    elif change == "tools":
        request["tools"] = []
    elif change == "sampling":
        request["temperature"] = 0.1
    else:
        request["max_tokens"] -= 1
    with pytest.raises(ValueError, match="exact causal"):
        record_curation_response(
            setup.config, setup.settings, setup.ledger, request, response("bad")
        )
    assert not setup.ledger.events


@pytest.mark.parametrize("change", ["usage", "truncated", "role", "native_conflict", "id", "prose"])
def test_malformed_original_candidate_does_not_become_a_selected_response(
    setup: SimpleNamespace, change: str
) -> None:
    payload = response("bad")
    if change == "usage":
        payload["usage"]["completion_tokens"] = True
    elif change == "truncated":
        payload["choices"][0]["finish_reason"] = "length"
    elif change == "role":
        payload["choices"][0]["message"]["role"] = "tool"
    elif change == "native_conflict":
        payload["choices"][0]["message"]["reasoning_content"] = "Different original text."
    elif change == "id":
        del payload["id"]
    else:
        del payload["choices"][0]["message"]["tool_calls"]
    with pytest.raises(ValueError, match=r"usage|response|IDs|reasoning|tool action"):
        generate(setup, payload)
    assert not setup.ledger.events


def test_real_submit_then_final_and_exact_completion_boundary(setup: SimpleNamespace) -> None:
    pair(setup, "submit_patch", used=7936)
    select(setup)
    with pytest.raises(ValueError, match="No model call"):
        generate(setup, response("premature-final", None))
    observe(setup)
    request = curation_request(setup.config, setup.settings, setup.ledger)
    assert request["max_tokens"] == 256
    assert "tools" not in request
    with pytest.raises(ValueError, match="real final"):
        generate(setup, response("empty-final", None, content=""))
    generate(setup, response("real-final", None, used=256))
    assert curation_view(setup.ledger).selected_completion_tokens == 8192
    with pytest.raises(ValueError, match="No model call"):
        curation_request(setup.config, setup.settings, setup.ledger)


def test_no_submit_or_final_is_inferred_when_remaining_action_budget_is_exhausted(
    setup: SimpleNamespace,
) -> None:
    pair(setup, used=7936)
    select(setup)
    observe(setup)
    with pytest.raises(ValueError, match="budget exhausted"):
        curation_request(setup.config, setup.settings, setup.ledger)
    assert curation_view(setup.ledger).sdk_actions == 1
    assert curation_view(setup.ledger).phase == "candidates"


def test_response_id_reuse_and_wrong_observation_are_refused(setup: SimpleNamespace) -> None:
    generate(setup, response("duplicate"))
    with pytest.raises(ValueError, match="reused"):
        generate(setup, response("duplicate"))
    generate(setup, response("different"))
    select(setup)
    with pytest.raises(ValueError, match="binding"):
        record_curation_result(setup.ledger, {"role": "tool", "content": "invented"})


def test_saved_phase_relabel_and_actor_context_tampering_fail_independent_request_reconstruction(
    setup: SimpleNamespace,
) -> None:
    finish(setup)
    events = list(setup.ledger.events)
    events[0] = events[0].model_copy(update={"kind": "final"})
    with pytest.raises(ValueError, match="phase was relabeled"):
        audit_curation_requests(
            setup.config, setup.settings, setup.ledger.model_copy(update={"events": events})
        )
    data = setup.ledger.model_dump()
    data["events"][0]["request"]["messages"][0]["content"] += "PRIVATE_INJECTION"
    with pytest.raises(ValueError, match="exact causal"):
        audit_curation_requests(
            setup.config, setup.settings, PublicCurationLedger.model_validate(data)
        )


@pytest.fixture
def route(
    setup: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    from gemma4_agent.trajectories import public_curation_rollout as runtime

    s = setup
    s.directory = tmp_path / "new-curation"
    s.executed = []
    s.requests = []
    s.contexts = 0
    s.stopped = 0
    s.payloads = [
        response("rejected-read", "run_command", content="REJECTED_ACTION"),
        response("selected-read"),
        response("selector-one", None, content='{"choice":"candidate_1"}'),
        response("selected-submit", "submit_patch"),
        response("rejected-check", "run_command"),
        response("selector-two", None, content='{"choice":"candidate_0"}'),
        response("real-final", None, content="Real final answer."),
    ]
    s.patch = "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-return 1\n+return 2\n"
    s.ctx = SimpleNamespace(patch_submitted=False, submitted_patch=None)

    def stop() -> None:
        s.stopped += 1

    def context(*args: Any, **kwargs: Any) -> SimpleNamespace:
        s.contexts += 1
        return s.ctx

    def instrument(ctx: Any, directory: Path, **kwargs: Any) -> dict[str, Any]:
        def execute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            s.executed.append((name, len(s.requests)))
            if name == "submit_patch":
                ctx.patch_submitted = True
                ctx.submitted_patch = s.patch
            result = {"status": "ok", "stdout": "MOCK_SDK_OBSERVATION", "exit_code": 0}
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
            name: (lambda name=name, **args: execute(name, args))
            for name in ["read_file", "run_command", "submit_patch"]
        }

    def respond(request: httpx.Request) -> httpx.Response:
        s.requests.append(json.loads(request.content))
        payload = s.payloads[len(s.requests) - 1]
        if isinstance(payload, Exception):
            raise payload
        return httpx.Response(200, json=payload)

    class Tokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
            return [0] * (
                len(json.dumps(messages)) + int(kwargs.get("add_generation_prompt", False))
            )

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [0] * len(text)

    s.ctx.stop_agent_session = stop
    s.tokenizer = Tokenizer()
    s.sandbox = SimpleNamespace(exec=lambda *args: SimpleNamespace(exit_code=0, stdout=s.patch))
    monkeypatch.setattr(runtime, "context", context)
    monkeypatch.setattr(runtime, "instrument_tools", instrument)
    monkeypatch.setattr(runtime, "public_tool_declarations", lambda _: deepcopy(s.tools))
    monkeypatch.setattr(
        ProviderCapture,
        "client",
        lambda self: CapturedClient(self, transport=httpx.MockTransport(respond)),
    )
    return s


def run_route(s: SimpleNamespace) -> dict[str, Any]:
    from gemma4_agent.trajectories.public_curation_rollout import public_curation_rollout

    return asyncio.run(
        public_curation_rollout(
            s.config,
            s.settings,
            s.sandbox,
            "unused",
            s.task,
            s.policy,
            s.selector,
            s.directory,
            s.tokenizer,
            s.tokenizer,
            teaching_hint=s.hint,
        )
    )


def test_route_executes_only_selected_actions_and_audits_all_captured_provider_and_sdk_data(
    route: SimpleNamespace,
) -> None:
    from gemma4_agent.trajectories.public_curation_rollout import audit_public_curation_generation

    result = run_route(route)
    assert result["error"] is None
    assert result["complete_curation"]
    assert route.contexts == route.stopped == 1
    assert route.executed == [("read_file", 3), ("submit_patch", 6)]
    assert len(route.requests) == result["provider"]["n_calls"] == 7
    assert route.requests[0]["messages"] == route.requests[1]["messages"]
    assert route.requests[3]["messages"] == route.requests[4]["messages"]
    for index in [0, 1, 3, 4, 6]:
        assert "PRIVATE_" not in json.dumps(route.requests[index])
        assert "REJECTED_ACTION" not in json.dumps(route.requests[index])
    proof = audit_public_curation_generation(
        route.config,
        route.settings,
        route.task,
        route.policy,
        route.selector,
        route.hint,
        route.directory,
        route.tokenizer,
        route.tokenizer,
    )
    assert proof["complete"]
    assert proof["actor_requests"] == 5
    assert not proof["accepted"]
    saved = json.loads((route.directory / "messages.json").read_bytes())
    saved[2]["reasoning_content"] += "POSTHOC_REWRITE"
    (route.directory / "messages.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="projection"):
        audit_public_curation_generation(
            route.config,
            route.settings,
            route.task,
            route.policy,
            route.selector,
            route.hint,
            route.directory,
            route.tokenizer,
            route.tokenizer,
        )


@pytest.mark.parametrize(
    "failure", ["reject", "selector_prose", "unknown_usage", "empty_final", "zero_native"]
)
def test_failed_route_retains_raw_calls_and_never_dispatches_rejected_or_repaired_actions(
    route: SimpleNamespace, failure: str
) -> None:
    if failure == "reject":
        route.payloads[2] = response("reject", None, content='{"choice":"reject_all"}')
    elif failure == "selector_prose":
        route.payloads[2] = response("bad", None, content='Choose this: {"choice":"candidate_1"}')
    elif failure == "unknown_usage":
        route.payloads[1]["usage"] = None
    elif failure == "empty_final":
        route.payloads[-1] = response("empty-final", None, content="")
    else:
        for payload in route.payloads:
            payload["choices"][0]["message"]["reasoning"] = ""
    result = run_route(route)
    assert result["error"]
    assert not result["training_qualified"]
    assert route.contexts == route.stopped == 1
    assert len(route.requests) == result["provider"]["n_calls"]
    if failure in {"reject", "selector_prose", "unknown_usage"}:
        assert route.executed == []
    else:
        assert route.executed == [("read_file", 3), ("submit_patch", 6)]
    assert (route.directory / "private-curation-ledger.json").exists()
