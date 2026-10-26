import asyncio
import json
from copy import deepcopy

import httpx
import pytest

from gemma4_agent.task_curation.contracts import audit_verdict
from gemma4_agent.task_curation.evidence import CHECKS, evidence_catalog, resolve_verdict
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.protocol import completion_budget, validate_protocol
from gemma4_agent.task_curation.requests import call, messages, request_body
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


@pytest.fixture
def candidate():
    return {
        "repo": "synthetic/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Keep `markup` [link](url).\r\n\nSecond behavior\u2028more\n",
        "test_patch": "assert result == 4\n",
        "patch": "production",
    }


@pytest.fixture
def answer():
    check = {
        "status": "pass",
        "reason": "synthetic source comparison",
        "issue_evidence": {"source": "issue", "start_line": 1, "end_line": 1},
        "test_evidence": {"source": "test_patch", "start_line": 1, "end_line": 1},
    }
    return {
        **{name: deepcopy(check) for name in CHECKS},
        "requested_behaviors": ["retain behavior"],
        "unsupported_test_requirements": [],
    }


def test_coordinates_preserve_markdown_crlf_and_unicode(candidate, answer):
    catalog = evidence_catalog(
        candidate, {"tests/z.py": "assert x\r\n", "tests/a.py": "assert y\n"}
    )
    assert catalog["test_file_0"]["path"] == "tests/a.py"
    answer["tests_match_issue"]["issue_evidence"]["end_line"] = len(catalog["issue"]["lines"])
    verdict = resolve_verdict(json.dumps(answer), catalog)
    assert verdict.tests_match_issue.issue_quote == candidate["problem_statement"]
    assert audit_verdict(verdict, candidate["problem_statement"], candidate["test_patch"])


@pytest.mark.parametrize(
    "change",
    [
        {"source": "production_patch"},
        {"source": "test_patch"},
        {"start_line": 99},
        {"end_line": 99},
        {"start_line": 2, "end_line": 1},
    ],
)
def test_invalid_or_wrong_source_is_not_repaired(candidate, answer, change):
    answer["tests_match_issue"]["issue_evidence"].update(change)
    with pytest.raises(TechnicalFailure, match="existing lines"):
        resolve_verdict(json.dumps(answer), evidence_catalog(candidate, None))


def test_empty_evidence_cannot_pass_alignment(candidate, answer):
    answer["tests_match_issue"]["issue_evidence"] = None
    verdict = resolve_verdict(json.dumps(answer), evidence_catalog(candidate, None))
    with pytest.raises(TechnicalFailure, match="both issue and test"):
        audit_verdict(verdict, candidate["problem_statement"], candidate["test_patch"])


def test_original_preservation_does_not_override_disclosure(candidate, answer):
    answer["no_solution_disclosure"]["status"] = "fail"
    verdict = resolve_verdict(json.dumps(answer), evidence_catalog(candidate, None))
    assert verdict.original_requirements_preserved.status == "pass"
    assert not audit_verdict(verdict, candidate["problem_statement"], candidate["test_patch"])


def test_rejudge_sources_omit_old_verdict_and_repair_reason(candidate):
    request = messages(
        "judge",
        candidate,
        candidate,
        "policy",
        verdict={"old": "private"},
        test_files={"tests/a.py": "assert result == 4\n"},
        production_files={"src/a.py": "def f(): return 4\n"},
        protocol="bounded_evidence_v2",
    )
    payload = json.loads(request[1]["content"])
    assert "judge_verdict" not in payload
    assert "candidate_issue" not in payload
    assert (
        "".join(line[1] for line in payload["candidate_evidence"]["issue"]["lines"])
        == candidate["problem_statement"]
    )
    assert payload["original_reference_post_patch_files"]["src/a.py"].startswith("def f")


def test_evidence_protocol_preserves_thinking(config):
    ordinary = request_body(config, [], "judge")
    direct = request_body(config, [], "judge", "bounded_evidence_v2")
    assert ordinary["chat_template_kwargs"]["thinking"] is True
    assert direct["chat_template_kwargs"] == {
        "thinking": True,
        "reasoning_effort": "low",
        "drop_thinking": False,
    }
    assert "ReferencedCheck" in direct["response_format"]["json_schema"]["schema"]["$defs"]
    assert "Check" in ordinary["response_format"]["json_schema"]["schema"]["$defs"]


@pytest.mark.parametrize(("prompt", "cap"), [(10000, 65536), (70000, 60048), (113664, 16384)])
def test_large_thinking_budget_keeps_whole_context(prompt, cap):
    assert completion_budget(prompt, 65536, 131072, "bounded_evidence_v2") == cap


@pytest.mark.parametrize("protocol", ["quoted_thinking_v1", "bounded_evidence_v2"])
def test_context_exhaustion_is_not_silent_truncation(protocol):
    with pytest.raises(TechnicalFailure, match="no truncation"):
        completion_budget(120000, 65536, 131072, protocol)


def test_ordinary_budget_is_not_silently_reduced():
    with pytest.raises(TechnicalFailure, match="no truncation"):
        completion_budget(70000, 65536, 131072, "quoted_thinking_v1")


def test_mock_thinking_wire_retains_original_answer_and_cost(tmp_path, config, answer):
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "synthetic-direct",
                "usage": {"prompt_tokens": 20, "completion_tokens": 30},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}],
            },
        )

    result = asyncio.run(
        call(
            config,
            tmp_path / "call",
            [],
            "judge",
            protocol="bounded_evidence_v2",
            transport=httpx.MockTransport(respond),
            count_tokens=lambda body: 20,
        )
    )
    assert result == json.dumps(answer)
    assert len(bodies) == 1
    assert bodies[0]["chat_template_kwargs"]["thinking"] is True
    assert (tmp_path / "call/provider.jsonl.gz").is_file()


def test_route_resolves_evidence_before_export(tmp_path, config, candidate, answer, monkeypatch):
    seen = []

    async def respond(*args, **kwargs):
        seen.append(kwargs["protocol"])
        return json.dumps(answer)

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    result = asyncio.run(
        curate_one(
            {"task_id": "synthetic", "task": candidate, "provenance": {}},
            tmp_path / "task",
            config,
            {"judge": "j", "repair": "r"},
            0,
            "bounded_evidence_v2",
        )
    )
    assert result["status"] == "accepted_original"
    assert result["training_qualified"] is False
    assert result["native_revalidated"] is False
    assert (
        result["versions"][0]["verdict"]["tests_match_issue"]["test_quote"]
        == candidate["test_patch"]
    )
    assert seen == ["bounded_evidence_v2"]


def test_unknown_protocol_refused():
    with pytest.raises(ValueError, match="Unknown"):
        validate_protocol("invented")
