import asyncio
import copy
import json
from pathlib import Path

import jsonschema
import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.evidence_compression import (
    PrefixVerdict,
    require_prefix_acceptance,
)
from gemma4_agent.trajectories.factual_stage import audit_grounded_stage, call_grounded_stage
from gemma4_agent.trajectories.guided_diagnostics import require_guided_diagnostic_settings
from gemma4_agent.trajectories.natural import NaturalSettings, review_request
from gemma4_agent.trajectories.prefix_scope import (
    PrefixScopePlan,
    PrefixScopeQuestion,
    prefix_scope_request,
    validate_prefix_scope,
    with_prefix_scope,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def messages() -> list[dict]:
    return [
        {"role": "system", "content": "Do not change existing tests."},
        {"role": "user", "content": "ISSUE_EVIDENCE_WITHHELD"},
        {"role": "assistant", "content": "Earlier goal remains discourse only."},
        {"role": "tool", "content": "OBSERVED_RESULT_WITHHELD"},
        {
            "role": "assistant",
            "reasoning_content": "I will run the reproducer and then the unit tests.",
            "content": "Both checks already passed.",
            "tool_calls": [
                {
                    "id": "PENDING_ID_WITHHELD",
                    "function": {
                        "name": "run_command",
                        "arguments": '{"command":"PENDING_ARGUMENT_WITHHELD"}',
                    },
                }
            ],
        },
        {"role": "tool", "content": "FUTURE_RESULT_WITHHELD"},
    ]


@pytest.fixture
def config() -> CollectionConfig:
    return CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", structured_output="json_schema"
    )


def plan_for(messages: list[dict]) -> PrefixScopePlan:
    rows = json.loads(prefix_scope_request(messages, 4)[-1]["content"])["prefix_scope_assertions"]
    return PrefixScopePlan(
        questions=[
            PrefixScopeQuestion(
                claim_source_id=row["source_id"],
                claimed_time="unclear",
                verification_question="What temporal scope does the original fragment assert?",
            )
            for row in rows
        ]
    )


def test_planner_is_blind_to_evidence_and_pending_action(messages: list[dict]) -> None:
    original = prefix_scope_request(messages, 4)
    text = json.dumps(original)
    assert all(
        sentinel not in text
        for sentinel in [
            "ISSUE_EVIDENCE_WITHHELD",
            "OBSERVED_RESULT_WITHHELD",
            "PENDING_ID_WITHHELD",
            "PENDING_ARGUMENT_WITHHELD",
            "FUTURE_RESULT_WITHHELD",
        ]
    )
    assert "Both checks already passed" in text
    assert "I will run the reproducer" in text
    changed = copy.deepcopy(messages)
    changed[4]["tool_calls"][0]["function"]["arguments"] = '{"command":"another command"}'
    changed[1]["content"] = "different evidence"
    changed[5]["content"] = "different future"
    assert prefix_scope_request(changed, 4) == original
    assert review_request("issue", changed, "policy", prefix_index=4) != review_request(
        "issue", messages, "policy", prefix_index=4
    )


@pytest.mark.parametrize("mutation", ["omit", "duplicate", "reverse", "invent"])
def test_exact_ordered_fragment_coverage_is_required(
    messages: list[dict], config: CollectionConfig, mutation: str
) -> None:
    plan = plan_for(messages)
    assert len(plan.questions) >= 2
    request = prefix_scope_request(messages, 4)
    schema = stage_response_format(config, request)["json_schema"]["schema"]
    jsonschema.validate(plan.model_dump(), schema)
    if mutation == "omit":
        plan.questions.pop()
    elif mutation == "duplicate":
        plan.questions[1] = plan.questions[0]
    elif mutation == "reverse":
        plan.questions.reverse()
    else:
        plan.questions[0].claim_source_id = "invented"
    with pytest.raises(ValueError, match="omitted, duplicated or reordered"):
        validate_prefix_scope(plan, messages, 4)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(plan.model_dump(), schema)


def test_notes_preserve_the_whole_original_review_and_never_accept_it(
    messages: list[dict],
) -> None:
    original = review_request("issue", messages, "policy", prefix_index=4)
    plan = plan_for(messages).model_dump()
    for row in plan["questions"]:
        row["claimed_time"] = "future_goal"
    annotated = with_prefix_scope(original, plan)
    payload = json.loads(annotated[-1]["content"])
    for key, value in json.loads(original[-1]["content"]).items():
        assert payload[key] == value
    assert original != annotated
    assert with_prefix_scope(original, None) is original
    # Even an erroneous plan label supplies no acceptance and cannot remove a verdict veto.
    verdict = PrefixVerdict.model_validate(
        {
            "decision": "reject",
            "uses_only_available_evidence": False,
            "no_future_observation_claims": False,
            "problems": ["A completed result was asserted without observations."],
        }
    )
    with pytest.raises(ValueError, match="Causal-prefix review rejected"):
        require_prefix_acceptance(verdict)
    with pytest.raises(ValueError, match="pending-message review"):
        with_prefix_scope(review_request("issue", messages, "policy"), plan)


def test_enabled_producer_and_auditor_bind_the_same_private_plan(
    messages: list[dict], config: CollectionConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gemma4_agent.trajectories.factual_stage as stage
    import gemma4_agent.trajectories.natural_factory as factory
    import gemma4_agent.trajectories.prefix_scope as scope

    calls = []
    plan = plan_for(messages)

    async def answer(config, directory, request):
        calls.append(request)
        directory.mkdir(parents=True, exist_ok=True)
        text = plan.model_dump_json() if directory.name == "prefix-scope" else "{}"
        (directory / "answer.txt").write_text(text)
        (directory / "effective_request.json").write_text(json.dumps(request))
        (directory / "usage.json").write_text('{"usage_complete":true}')
        return text, {"usage_complete": True}

    monkeypatch.setattr(scope, "structured_call", answer)
    monkeypatch.setattr(stage, "structured_call", answer)
    for module in [scope, stage]:
        monkeypatch.setattr(module, "check_structured_request", lambda *args: None)
        monkeypatch.setattr(module, "check_provider_lineage", lambda *args: None)
    monkeypatch.setattr(factory, "audit_review_answer", lambda *args: None)
    request = review_request("issue", messages, "policy", prefix_index=4)
    output = tmp_path / "critic"
    text, _ = asyncio.run(
        call_grounded_stage(config, request, messages, output, message_index=4, prefix_scope=True)
    )
    assert len(calls) == 2
    assert calls[0] == prefix_scope_request(messages, 4)
    assert calls[1] == with_prefix_scope(request, plan.model_dump())
    assert (
        audit_grounded_stage(config, request, messages, output, message_index=4, prefix_scope=True)
        == text
    )
    with pytest.raises(ValueError, match="Unregistered independent prefix scope"):
        audit_grounded_stage(config, request, messages, output, message_index=4)
    modified = copy.deepcopy(messages)
    modified[4]["content"] = "An altered claim."
    with pytest.raises(ValueError, match="altered language"):
        audit_grounded_stage(config, request, modified, output, message_index=4, prefix_scope=True)


def test_incomplete_plan_usage_stops_before_the_main_critic(
    messages: list[dict], config: CollectionConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gemma4_agent.trajectories.prefix_scope as scope

    async def incomplete(*args):
        return plan_for(messages).model_dump_json(), {"usage_complete": False}

    monkeypatch.setattr(scope, "structured_call", incomplete)
    with pytest.raises(ValueError, match="incomplete usage"):
        asyncio.run(
            call_grounded_stage(
                config,
                review_request("issue", messages, "policy", prefix_index=4),
                messages,
                tmp_path,
                message_index=4,
                prefix_scope=True,
            )
        )


def test_profile_is_opt_in_and_raw_diagnostics_cannot_use_it() -> None:
    assert NaturalSettings().independent_prefix_scope is False
    with pytest.raises(ValueError, match="no critics"):
        require_guided_diagnostic_settings(
            NaturalSettings(teaching_mode="reference_solution", independent_prefix_scope=True)
        )


@pytest.fixture
def empty_target(messages: list[dict]) -> list[dict]:
    messages[4]["content"] = ""
    messages[4]["reasoning_content"] = ""
    return messages


def test_empty_target_does_not_ask_the_planner_to_interpret_passive_discourse(
    empty_target: list[dict],
    config: CollectionConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gemma4_agent.trajectories.prefix_scope as scope

    async def forbidden(*args):
        pytest.fail("No original target language exists for a planner request")

    monkeypatch.setattr(scope, "structured_call", forbidden)
    output = tmp_path / "prefix-scope"
    assert asyncio.run(scope.call_prefix_scope(config, empty_target, output, message_index=4)) == {
        "questions": []
    }
    receipt = json.loads((output / "empty-scope.json").read_text())
    assert receipt["public_review_still_required"]
    assert receipt["model_called"] is False
    assert receipt["provider_usage_created"] is False
    assert scope.audit_prefix_scope(config, empty_target, output, message_index=4) == {
        "questions": []
    }
    assert {p.name for p in output.iterdir()} == {"empty-scope.json"}
    with pytest.raises(FileExistsError):
        asyncio.run(scope.call_prefix_scope(config, empty_target, output, message_index=4))


@pytest.mark.parametrize("mutation", ["target", "instructions", "index", "questions", "provider"])
def test_empty_scope_cannot_hide_a_claim_or_model_artifacts(
    empty_target: list[dict],
    config: CollectionConfig,
    tmp_path: Path,
    mutation: str,
) -> None:
    import gemma4_agent.trajectories.prefix_scope as scope

    output = tmp_path / "prefix-scope"
    asyncio.run(scope.call_prefix_scope(config, empty_target, output, message_index=4))
    index = 4
    if mutation == "target":
        empty_target[4]["content"] = "The tests already passed."
    elif mutation == "instructions":
        empty_target[0]["content"] = "Different passive instructions."
    elif mutation == "index":
        index = 2
    elif mutation == "questions":
        path = output / "empty-scope.json"
        data = json.loads(path.read_text())
        data["questions"] = [{"claim_source_id": "invented"}]
        path.write_text(json.dumps(data))
    else:
        (output / "provider.jsonl.gz").write_bytes(b"unexpected provider data")
    with pytest.raises(ValueError, match="Empty prefix scope"):
        scope.audit_prefix_scope(config, empty_target, output, message_index=index)


def test_empty_scope_keeps_main_public_review_and_its_refusal(
    empty_target: list[dict],
    config: CollectionConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gemma4_agent.trajectories.factual_stage as stage
    import gemma4_agent.trajectories.prefix_scope as scope

    calls = []

    async def forbidden(*args):
        pytest.fail("Empty target reached the language planner")

    async def critic(config, directory, request):
        calls.append(request)
        return json.dumps(
            {
                "decision": "reject",
                "uses_only_available_evidence": False,
                "no_future_observation_claims": True,
                "problems": ["The actual pending action violates the supplied public policy."],
            }
        ), {"usage_complete": True}

    monkeypatch.setattr(scope, "structured_call", forbidden)
    monkeypatch.setattr(stage, "structured_call", critic)
    original = review_request("issue", empty_target, "policy", prefix_index=4)
    text, _ = asyncio.run(
        call_grounded_stage(
            config, original, empty_target, tmp_path / "critic", message_index=4, prefix_scope=True
        )
    )
    assert len(calls) == 1
    payload = json.loads(calls[0][-1]["content"])
    assert payload["independent_prefix_scope_questions"] == {"questions": []}
    for key, value in json.loads(original[-1]["content"]).items():
        assert payload[key] == value
    with pytest.raises(ValueError, match="Causal-prefix review rejected"):
        require_prefix_acceptance(PrefixVerdict.model_validate_json(text))
