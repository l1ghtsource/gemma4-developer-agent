import asyncio
import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories import review_binding
from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactAction,
    CompactPlan,
    write_json,
)
from gemma4_agent.trajectories.evidence_compression import (
    EvidencePlan,
    ReviewBindingError,
    semantic_review_request,
)
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def review_case() -> dict[str, Any]:
    issue = "Return new."
    alignment = AlignmentDecision(
        decision="accept",
        reason="Required public return value",
        requirements=[
            {
                "identifier": "R1",
                "quote": issue,
                "meaning": "Return the new value",
                "patch_paths": ["core.py"],
            }
        ],
        unrelated_changes=[],
        check_script="",
    )
    rows: list[dict[str, Any]] = [
        {
            "tool": "read_file",
            "arguments": {"filepath": "core.py"},
            "result": {"status": "ok", "content": "old"},
        },
        {
            "tool": "edit_file",
            "arguments": {"filepath": "core.py", "old_string": "old", "new_string": "new"},
            "result": {"status": "ok"},
        },
        {
            "tool": "run_command",
            "arguments": {"command": "python /tmp/check.py"},
            "result": {"status": "ok", "stdout": "new\n", "stderr": "", "exit_code": 0},
        },
        {"tool": "submit_patch", "arguments": {}, "result": {"status": "ok"}},
    ]
    plan = CompactPlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in rows]
    )
    proposal = EvidencePlan(
        steps=plan.steps,
        source_steps=[[i] for i in range(len(rows))],
        omissions=[],
        requirement_coverage=[
            {
                "identifier": "R1",
                "step_indices": [0, 1, 2],
                "explanation": "Real source, edit and public check support the requirement",
            }
        ],
    )
    messages = [{"role": "tool", "content": json.dumps(row["result"])} for row in rows]
    config = CollectionConfig(
        version="teacher_factory_v6",
        mode="reference_rollout",
        rationale_mode="actions_only",
        docker_host="unused",
        gemma_tokenizer="unused",
        structured_output="json_schema",
        review_requirement_evidence=True,
        review_observation_line_index=True,
        review_quote_encoding="schema_enum",
        review_binding_attempts=3,
    )
    request = semantic_review_request(
        issue,
        alignment,
        rows,
        messages,
        proposal,
        "Review original issue and actual evidence",
        require_evidence=True,
        index_observations=True,
        exact_quotes=True,
    )
    return {
        "config": config,
        "original_request": request,
        "alignment": alignment,
        "plan": plan,
        "messages": messages,
        "issue": issue,
    }


def answer(*, wrong: str = "", reject: bool = False, satisfied: bool = True) -> str:
    return json.dumps(
        {
            "decision": "reject" if reject else "accept",
            "evidence_grounded": True,
            "preserves_requirements": not reject,
            "no_privileged_hindsight": True,
            "checks_meaningful": True,
            "problems": ["Actual requirement is unsatisfied"] if reject else [],
            "requirement_evidence": [
                {
                    "identifier": "R1",
                    "issue_quote": "Return new.",
                    "final_check_step": 2,
                    "command_excerpt": "step_index:2",
                    "observed_excerpt": "line_index:0",
                    "reported_wrong_output": wrong,
                    "interpretation": "The actually executed public check returns the required value.",
                    "satisfied": satisfied,
                }
            ],
        }
    )


def write_response(
    config: CollectionConfig, stage: Path, request: list[dict[str, str]], response: str
) -> dict[str, Any]:
    stage.mkdir(parents=True)
    wire = {
        "model": config.model,
        "messages": request,
        "temperature": 0.1,
        "max_tokens": config.planner_output_tokens,
        "stream": False,
        "chat_template_kwargs": {"reasoning_effort": config.planner_reasoning_effort},
        "response_format": stage_response_format(config, request),
    }
    usage = {"prompt_tokens": 20, "completion_tokens": 10}
    with gzip.open(stage / "requests.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"index": 0, "request": wire}) + "\n")
    with gzip.open(stage / "provider.jsonl.gz", "wt") as stream:
        stream.write(
            json.dumps(
                {
                    "index": 0,
                    "request": wire,
                    "status_code": 200,
                    "wall_s": 0.2,
                    "response": {"choices": [{"message": {"content": response}}], "usage": usage},
                }
            )
            + "\n"
        )
    summary = {
        "n_calls": 1,
        "n_requests": 1,
        "unfinished_requests": 0,
        "calls": [{"index": 0, "wall_s": 0.2, "usage": usage}],
        "usage_complete": True,
    }
    write_json(stage / "usage.json", summary)
    write_json(stage / "effective_request.json", request)
    (stage / "answer.txt").write_text(response)
    return summary


def install_responses(
    monkeypatch: pytest.MonkeyPatch, responses: list[str]
) -> list[list[dict[str, str]]]:
    calls = []

    async def provide(
        config: CollectionConfig, directory: Path, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, Any]]:
        response = responses[len(calls)]
        calls.append(deepcopy(messages))
        return response, write_response(config, directory, messages, response)

    monkeypatch.setattr(review_binding, "structured_call", provide)
    return calls


def test_binding_retry_keeps_real_evidence_and_every_costed_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_case: dict[str, Any]
) -> None:
    first, corrected = answer(wrong="FAIL"), answer()
    calls = install_responses(monkeypatch, [first, corrected])
    directory = tmp_path / "review"
    accepted = asyncio.run(
        review_binding.review_with_binding_repair(directory=directory, **review_case)
    )
    assert accepted.decision == "accept"
    assert len(calls) == 2
    original = json.loads(calls[0][-1]["content"])
    repaired = json.loads(calls[1][-1]["content"])
    feedback = repaired.pop("binding_repair_feedback")
    assert repaired == original
    assert feedback["previous_provider_answer"] == first
    assert feedback["validation_error_kind"] == "reported_wrong_output"
    assert (directory / "attempt-0/answer.txt").read_text() == first
    assert review_binding.audit_binding_review(directory=directory, **review_case) == accepted


@pytest.mark.parametrize("kind", ["reviewer_rejects", "unsatisfied_claim", "wrong_output_remains"])
def test_substantive_failures_never_get_a_local_acceptance_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_case: dict[str, Any], kind: str
) -> None:
    response = answer(reject=kind == "reviewer_rejects", satisfied=kind != "unsatisfied_claim")
    if kind == "wrong_output_remains":
        review_case["issue"] += " Observed wrong."
        review_case["messages"][2]["content"] = json.dumps(
            {"status": "ok", "stdout": "wrong", "exit_code": 0}
        )
        request = review_case["original_request"]
        payload = json.loads(request[-1]["content"])
        payload["original_issue"] = review_case["issue"]
        payload["executed_student_messages"] = review_case["messages"]
        request[-1]["content"] = json.dumps(payload)
        response = answer(wrong="wrong")
    calls = install_responses(monkeypatch, [response, answer()])
    with pytest.raises(ValueError, match=r"rejected|contradicts|still shows") as error:
        asyncio.run(review_binding.review_with_binding_repair(directory=tmp_path, **review_case))
    assert not isinstance(error.value, ReviewBindingError)
    assert len(calls) == 1
    metadata = json.loads((tmp_path / "binding-attempts.json").read_text())
    assert metadata["selected_attempt"] is None
    assert metadata["attempts"][0]["status"] == "semantic_rejection"


def test_binding_repairs_are_bounded_and_failed_answers_remain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_case: dict[str, Any]
) -> None:
    review_case["config"] = review_case["config"].model_copy(update={"review_binding_attempts": 2})
    calls = install_responses(monkeypatch, [answer(wrong="FAIL")] * 3)
    with pytest.raises(ReviewBindingError):
        asyncio.run(review_binding.review_with_binding_repair(directory=tmp_path, **review_case))
    assert len(calls) == 2
    assert (tmp_path / "attempt-0/answer.txt").exists()
    assert (tmp_path / "attempt-1/answer.txt").exists()
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize(
    "response",
    [
        '{"decision":"reject"}',
        '{"decision":"reject","requirement_evidence":[',
        '{"decision":"accept","checks_meaningful":false,"requirement_evidence":[',
        '{"decision":"accept","problems":["Bug remains"],"requirement_evidence":[',
    ],
)
def test_malformed_rejection_never_becomes_a_format_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_case: dict[str, Any], response: str
) -> None:
    calls = install_responses(monkeypatch, [response, answer()])
    with pytest.raises(ValueError, match="actual provider answer declares"):
        asyncio.run(review_binding.review_with_binding_repair(directory=tmp_path, **review_case))
    assert len(calls) == 1
    metadata = json.loads((tmp_path / "binding-attempts.json").read_text())
    assert metadata["attempts"][0]["status"] == "semantic_rejection"


def test_rejection_words_in_nested_evidence_are_not_root_verdicts() -> None:
    response = json.loads(answer())
    response["requirement_evidence"][0]["interpretation"] = (
        'The actual source contains {"decision":"reject"}, but this is public data.'
    )
    review_binding.require_no_declared_rejection(json.dumps(response))


@pytest.mark.parametrize(
    "corruption", ["original", "feedback", "provider_answer", "error_kind", "missing_attempt"]
)
def test_independent_binding_audit_rejects_changed_or_incomplete_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_case: dict[str, Any], corruption: str
) -> None:
    install_responses(monkeypatch, [answer(wrong="FAIL"), answer()])
    asyncio.run(review_binding.review_with_binding_repair(directory=tmp_path, **review_case))
    if corruption == "original":
        request = deepcopy(review_case["original_request"])
        request[-1]["content"] += " changed"
        write_json(tmp_path / "original_request.json", request)
    elif corruption == "feedback":
        path = tmp_path / "attempt-1/effective_request.json"
        request = json.loads(path.read_text())
        payload = json.loads(request[-1]["content"])
        payload["binding_repair_feedback"]["validation_error_kind"] = "changed"
        request[-1]["content"] = json.dumps(payload)
        write_json(path, request)
    elif corruption == "provider_answer":
        verdict = json.loads(answer())
        verdict["requirement_evidence"][0]["interpretation"] += " Changed text."
        response = json.dumps(verdict)
        (tmp_path / "attempt-1/answer.txt").write_text(response)
        write_json(tmp_path / "attempt-1/result.json", verdict)
        write_json(tmp_path / "result.json", verdict)
    elif corruption == "error_kind":
        path = tmp_path / "binding-attempts.json"
        metadata = json.loads(path.read_text())
        metadata["attempts"][0]["error_kind"] = "schema"
        write_json(path, metadata)
    else:
        (tmp_path / "attempt-0").rename(tmp_path / "hidden")
    with pytest.raises(ValueError, match=r"changed|differs|incomplete"):
        review_binding.audit_binding_review(directory=tmp_path, **review_case)


def test_audit_refuses_to_repair_a_genuine_rejection(
    tmp_path: Path, review_case: dict[str, Any]
) -> None:
    original = review_case["original_request"]
    rejected = answer(reject=True)
    feedback = review_binding.repair_review_request(
        original, rejected, "schema", "Pretend formatting error"
    )
    config = review_case["config"]
    write_response(config, tmp_path / "attempt-0", original, rejected)
    write_response(config, tmp_path / "attempt-1", feedback, answer())
    write_json(tmp_path / "original_request.json", original)
    write_json(
        tmp_path / "binding-attempts.json",
        {
            "schema": "semantic_binding_repair_v1",
            "max_attempts": 3,
            "selected_attempt": 1,
            "attempts": [
                {
                    "attempt": 0,
                    "status": "binding_error",
                    "error_kind": "schema",
                    "error": "Pretend formatting error",
                },
                {"attempt": 1, "status": "accepted"},
            ],
        },
    )
    write_json(tmp_path / "attempt-0/result.json", json.loads(rejected))
    write_json(tmp_path / "attempt-1/result.json", json.loads(answer()))
    write_json(tmp_path / "result.json", json.loads(answer()))
    with pytest.raises(ValueError, match="Semantic SFT review rejected"):
        review_binding.audit_binding_review(directory=tmp_path, **review_case)


def test_issue_authority_does_not_require_an_inferred_wrong_output(
    review_case: dict[str, Any],
) -> None:
    issue = "Input A produces new. Input B incorrectly produces old; both must return new."
    alignment = review_case["alignment"]
    alignment.requirements[0].quote = "Input A produces new."
    alignment.requirements[0].meaning = "Input A produces wrong output and should not match new."
    response = json.loads(answer())
    response["requirement_evidence"][0]["issue_quote"] = alignment.requirements[0].quote
    serialized = json.dumps(response)
    legacy = review_case["config"]
    with pytest.raises(ReviewBindingError, match="omits an issue-reported"):
        review_binding.validate_review_binding(
            legacy, serialized, alignment, review_case["plan"], review_case["messages"], issue
        )
    current = legacy.model_copy(update={"review_issue_authority": True})
    accepted = review_binding.validate_review_binding(
        current, serialized, alignment, review_case["plan"], review_case["messages"], issue
    )
    assert accepted.requirement_evidence[0].reported_wrong_output == ""


@pytest.mark.parametrize("line", [0, 1])
def test_issue_authority_binds_wrong_value_to_relevant_input(
    review_case: dict[str, Any], line: int
) -> None:
    issue = "Input A returns old incorrectly; it must return new. Input B must remain old."
    messages = review_case["messages"]
    messages[2]["content"] = json.dumps({"status": "ok", "stdout": "new\nold", "exit_code": 0})
    response = json.loads(answer(wrong="old"))
    response["requirement_evidence"][0]["observed_excerpt"] = f"line_index:{line}"
    serialized = json.dumps(response)
    legacy = review_case["config"]
    with pytest.raises(ValueError, match="still shows"):
        review_binding.validate_review_binding(
            legacy, serialized, review_case["alignment"], review_case["plan"], messages, issue
        )
    current = legacy.model_copy(update={"review_issue_authority": True})
    args = (current, serialized, review_case["alignment"], review_case["plan"], messages, issue)
    if line == 0:
        assert review_binding.validate_review_binding(*args).decision == "accept"
    else:
        with pytest.raises(ValueError, match="still shows") as error:
            review_binding.validate_review_binding(*args)
        assert not isinstance(error.value, ReviewBindingError)


def test_issue_authority_does_not_infer_wrong_input_from_a_grouped_output(
    review_case: dict[str, Any],
) -> None:
    issue = "Input A must change from old to new; input B must remain old."
    messages = review_case["messages"]
    messages[2]["content"] = json.dumps(
        {"status": "ok", "stdout": '{"A":"new","B":"old"}', "exit_code": 0}
    )
    current = review_case["config"].model_copy(update={"review_issue_authority": True})
    verdict = review_binding.validate_review_binding(
        current,
        answer(wrong="old"),
        review_case["alignment"],
        review_case["plan"],
        messages,
        issue,
    )
    assert verdict.decision == "accept"


def test_issue_authority_request_retains_every_actual_observation(
    review_case: dict[str, Any],
) -> None:
    original = review_case["original_request"]
    payload = json.loads(original[-1]["content"])
    proposal = EvidencePlan.model_validate(payload["preservation_map"])
    current = review_case["config"].model_copy(update={"review_issue_authority": True})
    revised = semantic_review_request(
        review_case["issue"],
        review_case["alignment"],
        payload["original_executed_ledger"],
        review_case["messages"],
        proposal,
        original[0]["content"],
        require_evidence=True,
        index_observations=True,
        exact_quotes=True,
        issue_authority=True,
    )
    new_payload = json.loads(revised[-1]["content"])
    assert new_payload.pop("original_issue_is_authoritative") is True
    assert "advisory hypotheses" in new_payload.pop("requirement_evidence_contract")
    payload.pop("requirement_evidence_contract")
    assert new_payload == payload
    review_binding.check_review_evidence(
        current,
        revised,
        review_case["alignment"],
        review_case["plan"],
        review_case["messages"],
        review_case["issue"],
    )
    with pytest.raises(ValueError, match="differs"):
        review_binding.check_review_evidence(
            current,
            original,
            review_case["alignment"],
            review_case["plan"],
            review_case["messages"],
            review_case["issue"],
        )
