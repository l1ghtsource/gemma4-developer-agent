import asyncio
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.causal_reasoning import CausalPrefixVerdict
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.reasoning_review import actual_answer, audit_note_review, review_note
from gemma4_agent.trajectories.structured import stage_response_format


@pytest.fixture
def config() -> CollectionConfig:
    return CollectionConfig(
        docker_host="test", gemma_tokenizer="test", structured_output="json_schema"
    )


@pytest.fixture
def stage_request() -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": json.dumps({"output_schema": CausalPrefixVerdict.model_json_schema()}),
        }
    ]


def answer(decision: str = "accept") -> str:
    return json.dumps(
        {
            "decision": decision,
            "uses_only_available_evidence": True,
            "no_future_observation_claims": True,
            "problems": [] if decision == "accept" else ["The claimed result was not observed."],
            "claim_checks": [
                {
                    "unit_index": 0,
                    "kind": "decision",
                    "assessment": "supported",
                    "derivation": "The source inspection is a proposed navigation action.",
                    "evidence_anchor_ids": [],
                }
            ],
        }
    )


def fake_provider(
    monkeypatch: pytest.MonkeyPatch, answers: list[str | None], *, complete: bool = True
) -> list[int]:
    allocations: list[int] = []

    async def call(
        config: CollectionConfig, directory: Path, stage_request: list[dict[str, str]]
    ) -> tuple[str, Any]:
        text = answers[len(allocations)]
        allocations.append(config.planner_output_tokens)
        directory.mkdir(parents=True)
        (directory / "effective_request.json").write_text(json.dumps(stage_request))
        wire = {
            "messages": stage_request,
            "max_tokens": config.planner_output_tokens,
            "model": config.model,
            "chat_template_kwargs": {"reasoning_effort": config.planner_reasoning_effort},
            "response_format": stage_response_format(config, stage_request),
        }
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": config.planner_output_tokens if text is None else 200,
        }
        response = {"choices": [{"message": {"content": text}}], "usage": usage}
        with gzip.open(directory / "requests.jsonl.gz", "wt") as stream:
            stream.write(json.dumps({"index": 0, "request": wire}) + "\n")
        with gzip.open(directory / "provider.jsonl.gz", "wt") as stream:
            stream.write(
                json.dumps(
                    {
                        "index": 0,
                        "request": wire,
                        "status_code": 200,
                        "response": response,
                        "wall_s": 1.0,
                    }
                )
                + "\n"
            )
        summary = {
            "usage_complete": complete,
            "n_calls": 1,
            "n_requests": 1,
            "unfinished_requests": int(not complete),
            "calls": [{"index": 0, "wall_s": 1.0, "usage": usage}],
        }
        (directory / "usage.json").write_text(json.dumps(summary))
        if text is None:
            raise ValueError("Stage has no completed costed answer")
        (directory / "answer.txt").write_text(text)
        return text, summary

    monkeypatch.setattr("gemma4_agent.trajectories.provider.structured_call", call)
    return allocations


def test_known_reasoning_exhaustion_retries_format_without_changing_request(
    config: CollectionConfig,
    stage_request: list[dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocations = fake_provider(monkeypatch, [None, answer()])
    verdict = asyncio.run(review_note(config, tmp_path, stage_request))
    assert allocations == [8192, 16384]
    assert audit_note_review(config, tmp_path, stage_request) == verdict
    registration = tmp_path / "reviewer-attempts.json"
    data = json.loads(registration.read_text())
    data["selected_attempt"] = 0
    registration.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="valid semantic verdict"):
        audit_note_review(config, tmp_path, stage_request)


def test_valid_semantic_rejection_is_not_retried_for_acceptance(
    config: CollectionConfig,
    stage_request: list[dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocations = fake_provider(monkeypatch, [answer("reject")])
    verdict = asyncio.run(review_note(config, tmp_path, stage_request))
    assert verdict.decision == "reject"
    assert allocations == [8192]
    assert audit_note_review(config, tmp_path, stage_request) == verdict


def test_malformed_rejection_cannot_be_replaced_by_format_acceptance(
    config: CollectionConfig,
    stage_request: list[dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_provider(monkeypatch, ['{"decision":"reject",', answer()])
    with pytest.raises(ValueError, match="earlier malformed rejection"):
        asyncio.run(review_note(config, tmp_path, stage_request))
    with pytest.raises(ValueError, match="earlier malformed rejection"):
        audit_note_review(config, tmp_path, stage_request)


def test_unknown_provider_cost_cannot_be_hidden_by_retry(
    config: CollectionConfig,
    stage_request: list[dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocations = fake_provider(monkeypatch, [None], complete=False)
    with pytest.raises(ValueError, match="no completed costed answer"):
        asyncio.run(review_note(config, tmp_path, stage_request))
    assert allocations == [8192]


def test_stored_explanation_is_bound_to_actual_provider_bytes(
    config: CollectionConfig,
    stage_request: list[dict[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_provider(monkeypatch, [answer()])
    asyncio.run(review_note(config, tmp_path, stage_request))
    (tmp_path / "reviewer/answer.txt").write_text(answer("reject"))
    with pytest.raises(ValueError, match="actual provider response"):
        actual_answer(tmp_path / "reviewer")
