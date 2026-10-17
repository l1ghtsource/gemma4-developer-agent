import asyncio
import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_observation_claims,
    normalize_response,
    public_generation_request,
    review_request,
)
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture
from gemma4_agent.trajectories.selection import audit_response_selection, select_public_response


def response(text: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": text,
                    "tool_calls": [
                        {
                            "id": "actual-call",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"filepath":"core.py"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


@pytest.fixture
def selection_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class TeacherTokenizer:
        def apply_chat_template(self, *_: Any, **__: Any) -> list[int]:
            return [1] * 40

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: TeacherTokenizer())
        ),
    )
    state = SimpleNamespace(
        payloads=[
            response("The listing confirms MissingUserModel exists."),
            response("The tests already passed; now inspect the source."),
            response("The implementation is not visible yet; read it before choosing an edit."),
        ],
        solver_requests=[],
        critic_requests=[],
        malformed_critic=False,
        no_usage=False,
        factual=False,
        factual_requests=[],
        malformed_factual=False,
        invented_factual_expression=False,
        evidence_brief=False,
        brief_requests=[],
        brief_usage=True,
        assertion_review=False,
        assertion_requests=[],
        assertion_usage=True,
        scope_requests=[],
        scope_usage=True,
        accepting_factual=False,
        prefix_scope=False,
        prefix_scope_requests=[],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][0]["content"].startswith("Read only the supplied original language"):
            state.prefix_scope_requests.append(body)
            payload = json.loads(body["messages"][-1]["content"])
            result = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "questions": [
                                        {
                                            "claim_source_id": row["source_id"],
                                            "claimed_time": "unclear",
                                            "verification_question": "What does this original fragment actually claim?",
                                        }
                                        for row in payload["prefix_scope_assertions"]
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            }
        elif body["messages"][0]["content"].startswith("Plan verification questions"):
            state.scope_requests.append(body)
            payload = json.loads(body["messages"][-1]["content"])
            result = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "questions": [
                                        {
                                            "claim_source_id": row["source_id"],
                                            "scope": "unclear",
                                            "verification_question": "SCOPE_PLAN_METADATA: what does this exact fragment claim?",
                                        }
                                        for row in payload["scope_assertions"]
                                    ]
                                }
                            )
                        }
                    }
                ],
                **(
                    {"usage": {"prompt_tokens": 120, "completion_tokens": 25}}
                    if state.scope_usage
                    else {}
                ),
            }
        elif body["messages"][0]["content"].startswith("Check each supplied original assertion"):
            state.assertion_requests.append(body)
            payload = json.loads(body["messages"][-1]["content"])
            result = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "assessments": [
                                        {
                                            "claim_source_id": row["source_id"],
                                            "status": "unestablished"
                                            if "innermost" in row["text"]
                                            else "nonfactual",
                                            "evidence": [],
                                            "explanation": "Independent refusal: no source establishes this claimed ordering.",
                                        }
                                        for row in payload["assertions"]
                                    ]
                                }
                            )
                        }
                    }
                ],
                **(
                    {"usage": {"prompt_tokens": 140, "completion_tokens": 30}}
                    if state.assertion_usage
                    else {}
                ),
            }
        elif body["messages"][0]["content"].startswith(
            "Describe what the supplied earlier public evidence"
        ):
            state.brief_requests.append(body)
            result = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "notes": [],
                                    "limitations": "Only the original issue is available.",
                                }
                            )
                        }
                    }
                ],
                **(
                    {"usage": {"prompt_tokens": 180, "completion_tokens": 30}}
                    if state.brief_usage
                    else {}
                ),
            }
        elif body["messages"][0]["content"].startswith("FACTUAL_POLICY\n\n"):
            state.factual_requests.append(body)
            payload = json.loads(body["messages"][-1]["content"])
            assertion = payload["indexed_assertions"][0]
            answer = {
                "claims": [
                    {
                        "message_index": assertion["message_index"],
                        "claim_source_id": assertion["source_id"],
                        "evidence_indices": [1],
                        "kind": "python_expression",
                        "source_quote": "0.7 == 0"
                        if state.invented_factual_expression
                        else "0.6 == 0",
                        "function_name": "",
                        "expected_posonly": [],
                        "expected_regular": [],
                        "expected_kwonly": [],
                        "expected_exit_code": None,
                        "expected_test_counts": {},
                        "expected_failed_ids": [],
                    }
                ],
                "unsupported_claim_ids": [],
                "supported_nonprobeable": [],
                "extraction_notes": "Only the actual pending comparison is checked.",
            }
            if state.accepting_factual:
                answer["claims"] = []
            if payload.get("complete_assertion_compilation"):
                answer = {
                    "compiled_assertions": [
                        {
                            "claim_source_id": row["source_id"],
                            "disposition": "nonfactual",
                        }
                        for row in payload["indexed_assertions"]
                    ],
                    "extraction_notes": answer["extraction_notes"],
                }
            result = {
                "choices": [
                    {"message": {"content": "{" if state.malformed_factual else json.dumps(answer)}}
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 40},
            }
        elif body["messages"][0]["content"] == "CRITIC_POLICY":
            state.critic_requests.append(body)
            pending = json.loads(body["messages"][-1]["content"])["pending_generated_message"]
            bad = "tests already passed" in pending.get("reasoning_content", "")
            answer = {
                "decision": "reject" if bad else "accept",
                "uses_only_available_evidence": not bad,
                "no_future_observation_claims": True,
                "problems": ["CRITIC_ADVICE_NEVER_ENTER_SOLVER"] if bad else [],
            }
            text = "{" if state.malformed_critic else json.dumps(answer)
            result = {
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 30},
            }
        else:
            state.solver_requests.append(body)
            result = deepcopy(state.payloads[len(state.solver_requests) - 1])
            if state.no_usage:
                result.pop("usage")
        return httpx.Response(200, json=result)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        ProviderCapture, "client", lambda capture: CapturedClient(capture, transport=transport)
    )
    config = CollectionConfig(
        docker_host="unix:///unused",
        gemma_tokenizer="unused",
        teacher_tokenizer="teacher",
        structured_output="json_schema",
    )
    prefix = [
        {"role": "system", "content": "PUBLIC_POLICY"},
        {"role": "user", "content": "Fix the return value."},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"filepath": {"type": "string"}},
                    "required": ["filepath"],
                },
            },
        }
    ]
    request = public_generation_request(config, NaturalSettings(), prefix, tools, final=False)
    capture = ProviderCapture(tmp_path)
    directory = tmp_path / "response-selection/message-2"

    def normalize(raw: dict[str, Any]) -> dict[str, Any]:
        return normalize_response(raw, {"read_file"}, final=False, minimum_reasoning=0)

    def validate(message: dict[str, Any]) -> None:
        check_observation_claims(prefix, message)

    def critic(message: dict[str, Any]) -> list[dict[str, str]]:
        return review_request(
            "Fix the return value.", [*prefix, message], "CRITIC_POLICY", prefix_index=2
        )

    async def run(attempts: int = 3) -> dict[str, Any]:
        async with capture.client() as client:
            return await select_public_response(
                config,
                client,
                capture,
                request,
                directory,
                attempts=attempts,
                message_index=2,
                normalize=normalize,
                validate=validate,
                review_request=critic,
                factual_prefix=prefix if state.factual else None,
                factual_issue="Fix the return value.",
                factual_policy="FACTUAL_POLICY",
                independent_evidence_brief=state.evidence_brief,
                independent_assertion_review=state.assertion_review,
                independent_prefix_scope=state.prefix_scope,
            )

    def audit(
        selected: dict[str, Any] | None, calls: list[dict[str, Any]] | None = None
    ) -> list[int]:
        return audit_response_selection(
            config,
            directory,
            request,
            calls if calls is not None else capture.calls,
            selected,
            attempts=3,
            message_index=2,
            normalize=normalize,
            validate=validate,
            review_request=critic,
            factual_prefix=prefix if state.factual else None,
            factual_issue="Fix the return value.",
            factual_policy="FACTUAL_POLICY",
            independent_evidence_brief=state.evidence_brief,
            independent_assertion_review=state.assertion_review,
            independent_prefix_scope=state.prefix_scope,
        )

    return state, capture, directory, run, audit


def test_selection_uses_identical_public_prefix_and_preserves_exact_native_response(selection_run):
    state, capture, directory, run, audit = selection_run
    selected = asyncio.run(run())
    assert selected == normalize_response(
        state.payloads[2], {"read_file"}, final=False, minimum_reasoning=0
    )
    assert state.solver_requests == [state.solver_requests[0]] * 3
    assert "CRITIC_ADVICE" not in json.dumps(state.solver_requests)
    assert len(state.critic_requests) == 2
    assert capture.summary()["n_calls"] == 3
    assert capture.summary()["usage_complete"]
    record = json.loads((directory / "selection.json").read_text())
    assert [row["status"] for row in record["candidates"]] == [
        "deterministic_reject",
        "critic_reject",
        "selected",
    ]
    assert audit(selected) == [0, 1, 2]
    with gzip.open(directory.parent.parent / "provider.jsonl.gz", "rt") as stream:
        assert len(stream.read().splitlines()) == 3


def test_factual_selection_rejects_wrong_actual_thought_before_execution(selection_run):
    state, capture, directory, run, audit = selection_run
    state.factual = True
    state.payloads = [response("0.6 == 0 is True."), response("0.6 == 0 is False.")]
    selected = asyncio.run(run())
    assert selected["reasoning_content"] == "0.6 == 0 is False."
    record = json.loads((directory / "selection.json").read_text())
    assert [row["status"] for row in record["candidates"]] == ["factual_reject", "selected"]
    assert len(state.critic_requests) == 1
    assert len(state.factual_requests) == 2
    assert state.solver_requests[0] == state.solver_requests[1]
    assert "extraction_notes" not in json.dumps(state.solver_requests)
    assert capture.summary()["n_calls"] == 2
    assert audit(selected) == [0, 1]
    stage = directory / "candidate-0/factual/effective_request.json"
    payload = json.loads(stage.read_text())
    payload[-1]["content"] += "PRIVATE_FUTURE"
    stage.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="altered or non-public"):
        audit(selected)


def test_independent_brief_is_blind_costed_and_audited_without_solver_feedback(selection_run):
    state, capture, directory, run, audit = selection_run
    state.factual = state.evidence_brief = True
    state.payloads = [response("0.6 == 0 is True."), response("0.6 == 0 is False.")]
    selected = asyncio.run(run())
    assert len(state.brief_requests) == 3
    assert state.brief_requests[0] == state.brief_requests[1]
    assert "reasoning_content" not in json.dumps(state.brief_requests)
    assert "0.6 == 0" not in json.dumps(state.brief_requests)
    assert "independent_evidence_notes" in state.factual_requests[0]["messages"][-1]["content"]
    assert "independent_evidence_notes" not in json.dumps(state.solver_requests)
    assert capture.summary()["n_calls"] == 2
    for index in [0, 1]:
        usage = json.loads(
            (directory / f"candidate-{index}/factual/evidence-brief/usage.json").read_text()
        )
        assert usage["n_calls"] == 1
        assert usage["usage_complete"]
    assert audit(selected) == [0, 1]
    stage = directory / "candidate-0/factual/evidence-brief/effective_request.json"
    request = json.loads(stage.read_text())
    request[-1]["content"] += "PENDING_ASSERTION"
    stage.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="Evidence brief saw assertions"):
        audit(selected)


def test_unknown_brief_usage_aborts_before_main_critic_and_execution(selection_run):
    state, _, directory, run, _ = selection_run
    state.factual = state.evidence_brief = True
    state.brief_usage = False
    state.payloads = [response("0.6 == 0 is False.")]
    with pytest.raises(ValueError, match=r"costed|usage"):
        asyncio.run(run())
    assert not state.factual_requests
    assert not state.critic_requests
    assert not (directory / "selection.json").exists()


@pytest.mark.parametrize("failure", ["malformed_factual", "invented_factual_expression"])
def test_factual_compiler_error_aborts_without_claiming_semantic_detection(selection_run, failure):
    state, capture, directory, run, _ = selection_run
    state.factual = True
    state.payloads = [response("0.6 == 0 is False.")]
    setattr(state, failure, True)
    with pytest.raises(ValueError, match=r"Expecting|absent"):
        asyncio.run(run())
    assert capture.summary()["n_calls"] == 1
    assert not state.critic_requests
    assert not (directory / "selection.json").exists()


def test_all_rejected_real_responses_are_independently_auditable(selection_run) -> None:
    state, _, _, run, audit = selection_run
    state.payloads[2] = deepcopy(state.payloads[1])
    with pytest.raises(ValueError, match="All declared"):
        asyncio.run(run())
    assert audit(None) == [0, 1, 2]


def test_failed_selection_audit_cannot_discard_an_accepting_candidate(selection_run) -> None:
    _, _, directory, run, audit = selection_run
    asyncio.run(run())
    path = directory / "selection.json"
    record = json.loads(path.read_text())
    record["selected_provider_index"] = None
    record["candidates"][-1].update(status="critic_reject", error="Invented rejection")
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="discarded an accepting"):
        audit(None)


@pytest.mark.parametrize("change", ["context", "response", "winner", "status", "omission"])
def test_independent_selection_audit_rejects_changed_lineage(selection_run, change: str):
    _, capture, directory, run, audit = selection_run
    selected = asyncio.run(run())
    calls = deepcopy(capture.calls)
    if change == "context":
        calls[0]["request"]["messages"].append({"role": "user", "content": "PRIVATE_FEEDBACK"})
    elif change == "response":
        calls[2]["response"]["choices"][0]["message"]["reasoning_content"] = (
            "Reconstructed reasoning."
        )
    elif change == "winner":
        selected["reasoning_content"] = "Reconstructed reasoning."
    else:
        p = directory / "selection.json"
        record = json.loads(p.read_text())
        if change == "status":
            record["candidates"][1]["status"] = "deterministic_reject"
        else:
            record["candidates"].pop(1)
        p.write_text(json.dumps(record))
    with pytest.raises(
        ValueError, match=r"changed context|provider bytes|rewrote|relabeled|candidate cap"
    ):
        audit(selected, calls)


def test_exhaustion_never_executes_or_exports_rejected_candidates(selection_run):
    _, capture, directory, run, _ = selection_run
    with pytest.raises(ValueError, match="All declared"):
        asyncio.run(run(2))
    assert capture.summary()["n_calls"] == 2
    record = json.loads((directory / "selection.json").read_text())
    assert record["selected_provider_index"] is None
    assert all(row["status"] != "selected" for row in record["candidates"])


def test_unknown_usage_aborts_without_silent_resampling(selection_run):
    state, capture, _, run, _ = selection_run
    state.no_usage = True
    with pytest.raises(RuntimeError, match="incomplete provider usage"):
        asyncio.run(run())
    assert capture.summary()["n_calls"] == 1
    assert not capture.summary()["usage_complete"]
    assert not state.critic_requests


def test_malformed_critic_is_not_recorded_as_semantic_detection(selection_run):
    state, capture, _, run, _ = selection_run
    state.payloads = [state.payloads[1]]
    state.malformed_critic = True
    with pytest.raises(ValueError, match="Expecting"):
        asyncio.run(run())
    assert capture.summary()["n_calls"] == 1
    assert len(state.critic_requests) == 1


def test_independent_assertion_refusal_vetoes_an_accepting_compiler_without_feedback(selection_run):
    state, _, directory, run, audit = selection_run
    state.factual = state.assertion_review = state.accepting_factual = True
    state.payloads = [
        response("The attributes wrap innermost."),
        response("Read the implementation next."),
    ]
    selected = asyncio.run(run())
    record = json.loads((directory / "selection.json").read_text())
    assert [r["status"] for r in record["candidates"]] == ["factual_reject", "selected"]
    assert "Independent assertion review refused" in record["candidates"][0]["error"]
    assert len(state.assertion_requests) == 2
    assert len(state.scope_requests) == 2
    assert "SCOPE_PLAN_METADATA" in json.dumps(state.assertion_requests)
    assert "SCOPE_PLAN_METADATA" not in json.dumps(state.solver_requests)
    assert "extraction_notes" not in json.dumps(state.assertion_requests)
    assert "independent_evidence_notes" not in json.dumps(state.assertion_requests)
    assert "Independent refusal" not in json.dumps(state.solver_requests)
    assert state.solver_requests[0] == state.solver_requests[1]
    assert audit(selected) == [0, 1]
    for index in [0, 1]:
        stage = directory / f"candidate-{index}/factual"
        assert all(
            row["disposition"] == "nonfactual"
            for row in json.loads((stage / "answer.txt").read_text())["compiled_assertions"]
        )
        assert json.loads((stage / "assertion-review/usage.json").read_text())["usage_complete"]
        scope_usage = json.loads((stage / "assertion-review/scope-plan/usage.json").read_text())
        assert scope_usage["usage_complete"]
        assert scope_usage["n_calls"] == 1
    stage = directory / "candidate-0/factual/assertion-review/effective_request.json"
    request = json.loads(stage.read_text())
    request[-1]["content"] += "COMPILER_VERDICT"
    stage.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="undeclared context"):
        audit(selected)


def test_unknown_assertion_usage_aborts_without_main_review_or_resampling(selection_run):
    state, _, directory, run, _ = selection_run
    state.factual = state.assertion_review = True
    state.assertion_usage = False
    state.payloads = [response("Read the implementation next.")]
    with pytest.raises(ValueError, match=r"costed|usage"):
        asyncio.run(run())
    assert len(state.solver_requests) == 1
    assert not state.factual_requests
    assert not state.critic_requests
    assert not (directory / "selection.json").exists()


def test_unknown_scope_planning_usage_aborts_before_assessment_or_resampling(selection_run):
    state, _, directory, run, _ = selection_run
    state.factual = state.assertion_review = True
    state.scope_usage = False
    state.payloads = [response("Read the implementation next.")]
    with pytest.raises(ValueError, match=r"costed|usage"):
        asyncio.run(run())
    assert len(state.solver_requests) == len(state.scope_requests) == 1
    assert not state.assertion_requests
    assert not state.factual_requests
    assert not state.critic_requests
    assert not (directory / "selection.json").exists()


@pytest.mark.parametrize("mutation", ["request", "answer", "provider"])
def test_scope_planner_context_and_original_answer_are_independently_audited(
    selection_run, mutation: str
):
    state, _, directory, run, audit = selection_run
    state.factual = state.assertion_review = state.accepting_factual = True
    state.payloads = [response("Read the implementation next.")]
    selected = asyncio.run(run())
    assert audit(selected) == [0]
    stage = directory / "candidate-0/factual/assertion-review/scope-plan"
    if mutation == "request":
        path = stage / "effective_request.json"
        request = json.loads(path.read_text())
        request[-1]["content"] += "UNDECLARED_TOOL_EVIDENCE"
        path.write_text(json.dumps(request))
    elif mutation == "answer":
        path = stage / "answer.txt"
        plan = json.loads(path.read_text())
        plan["questions"][0]["scope"] = "general_or_exclusive"
        path.write_text(json.dumps(plan))
    else:
        path = stage / "provider.jsonl.gz"
        with gzip.open(path, "rt") as stream:
            row = json.loads(stream.read())
        row["response"]["usage"]["completion_tokens"] += 1
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match=r"context|answer|usage|provider|Provider|cost"):
        audit(selected)


def test_prefix_scope_is_private_costed_metadata_with_the_same_selection_vetoes(selection_run):
    state, _capture, directory, run, audit = selection_run
    state.prefix_scope = True
    selected = asyncio.run(run())
    assert selected == normalize_response(
        state.payloads[2], {"read_file"}, final=False, minimum_reasoning=0
    )
    assert len(state.prefix_scope_requests) == len(state.critic_requests) == 2
    assert all(
        "independent_prefix_scope_questions" in json.loads(request["messages"][-1]["content"])
        for request in state.critic_requests
    )
    for request in state.prefix_scope_requests:
        payload = json.loads(request["messages"][-1]["content"])
        assert "pending_generated_message" not in payload
        assert "prior_actual_messages" not in payload
        assert "core.py" not in json.dumps(payload)
    assert all("prefix_scope" not in json.dumps(request) for request in state.solver_requests)
    assert audit(selected) == [0, 1, 2]
    answer = directory / "candidate-1/review/prefix-scope/answer.txt"
    answer.write_text(answer.read_text().replace('"unclear"', '"future_goal"'))
    with pytest.raises(ValueError, match=r"(?i)answer|provider|response"):
        audit(selected)
