import asyncio
import json

import httpx
import pytest

from gemma4_agent.task_curation.contracts import Verdict, audit_verdict
from gemma4_agent.task_curation.failures import TechnicalFailure, failure_record
from gemma4_agent.task_curation.requests import call
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.trajectories.contracts import CollectionConfig


@pytest.fixture
def config():
    return CollectionConfig(
        docker_host="unused",
        gemma_tokenizer="unused",
        teacher_tokenizer="unused",
        teacher_protocol="deepseek_vllm",
        model="deepseek-v4.1-flash-local",
        structured_output="json_schema",
        teacher_encoding_path="unused",
        teacher_encoding_sha256="a" * 64,
        planner_output_tokens=2048,
    )


@pytest.mark.parametrize(
    ("finish", "usage", "content", "code"),
    [
        ("length", {"prompt_tokens": 20, "completion_tokens": 2048}, "{", "output_truncated"),
        ("length", None, "{", "usage_incomplete"),
        ("stop", None, "{}", "usage_incomplete"),
        ("stop", {"prompt_tokens": 20, "completion_tokens": 5}, None, "empty_answer"),
        (
            "tool_calls",
            {"prompt_tokens": 20, "completion_tokens": 5},
            "{}",
            "unexpected_finish_reason",
        ),
        ("stop", {"prompt_tokens": 20, "completion_tokens": 2049}, "{}", "completion_cap_exceeded"),
        ("stop", {"prompt_tokens": 20, "completion_tokens": -1}, "{}", "usage_invalid"),
    ],
)
def test_known_finish_and_unknown_usage_are_separate(
    tmp_path, config, finish, usage, content, code
):
    def respond(request):
        return httpx.Response(
            200,
            json={
                "id": "mock",
                "usage": usage,
                "choices": [{"finish_reason": finish, "message": {"content": content}}],
            },
        )

    with pytest.raises(TechnicalFailure) as caught:
        asyncio.run(
            call(
                config,
                tmp_path / "call",
                [],
                "judge",
                transport=httpx.MockTransport(respond),
                count_tokens=lambda _: 10,
            )
        )
    assert caught.value.code == code
    detail = json.loads((tmp_path / "call/technical-failure.json").read_text())
    assert detail["details"]["finish_reason"] == finish
    assert detail["details"]["usage"] == usage
    assert detail["semantic_verdict"] is None
    assert detail["automatic_retry"] is False
    assert (tmp_path / "call/provider.jsonl.gz").is_file()
    assert not (tmp_path / "call/answer.txt").exists()


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("http", "provider_http_error"),
        ("timeout", "request_timeout"),
        ("connection", "transport_error"),
        ("bad_json", "invalid_provider_json"),
    ],
)
def test_request_failures_keep_usage_without_retry(tmp_path, config, kind, code):
    calls = []

    def respond(request):
        calls.append(request)
        if kind == "http":
            return httpx.Response(503, json={"error": "mock unavailable"})
        if kind == "timeout":
            raise httpx.ReadTimeout("mock timeout", request=request)
        if kind == "connection":
            raise httpx.ConnectError("mock connection", request=request)
        return httpx.Response(200, text="{bad")

    with pytest.raises(TechnicalFailure) as caught:
        asyncio.run(
            call(
                config,
                tmp_path / "call",
                [],
                "judge",
                transport=httpx.MockTransport(respond),
                count_tokens=lambda _: 10,
            )
        )
    assert caught.value.code == code
    assert len(calls) == 1
    assert (tmp_path / "call/usage.json").is_file()
    assert (tmp_path / "call/requests.jsonl.gz").is_file()


def test_citation_reports_check_and_source_without_accepting_it():
    check = {"status": "pass", "reason": "mock", "issue_quote": "first", "test_quote": "assert x"}
    raw = dict.fromkeys(
        [
            "no_solution_disclosure",
            "tests_match_issue",
            "reference_patch_matches_issue",
            "original_requirements_preserved",
        ],
        check,
    )
    raw["tests_match_issue"] = {**check, "issue_quote": "rewritten quote"}
    verdict = Verdict.model_validate(
        raw | {"requested_behaviors": ["first"], "unsupported_test_requirements": []}
    )
    with pytest.raises(TechnicalFailure) as caught:
        audit_verdict(verdict, "first", "assert x")
    detail = failure_record(caught.value, "judge-1")
    assert detail["code"] == "citation_mismatch"
    assert detail["stage"] == "judge-1"
    assert detail["details"] == {
        "check": "tests_match_issue",
        "field": "issue_quote",
        "allowed_sources": ["candidate_issue"],
    }


@pytest.mark.parametrize(
    ("answer", "code"), [("{broken", "invalid_answer_json"), ("{}", "answer_schema_mismatch")]
)
def test_route_keeps_schema_failure_separate_from_semantics(
    tmp_path, monkeypatch, config, answer, code
):
    calls = []

    async def respond(*args, **kwargs):
        calls.append(1)
        return answer

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    task = {
        "repo": "synthetic/repo",
        "base_commit": "a" * 40,
        "problem_statement": "first",
        "test_patch": "assert x",
        "patch": "fix",
    }
    result = asyncio.run(
        curate_one(
            {"task_id": "synthetic", "task": task, "provenance": {}},
            tmp_path / "task",
            config,
            {"judge": "j", "repair": "r"},
            2,
        )
    )
    assert result["technical_failure"]["code"] == code
    assert result["technical_failure"]["stage"] == "judge-0"
    assert result["status"] == "technical_failure"
    assert result["judge_passed"] is False
    assert len(calls) == 1
