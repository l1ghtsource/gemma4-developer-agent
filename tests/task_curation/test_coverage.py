import asyncio
import json
import tarfile
from copy import deepcopy
from typing import Any

import httpx
import jsonschema
import pytest

from gemma4_agent.task_curation.behavioral_contract import behavioral_catalog
from gemma4_agent.task_curation.contracts import sha_file
from gemma4_agent.task_curation.coverage import audit_coverage, coverage_schema
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.requests import call as actual_call
from gemma4_agent.task_curation.requests import messages, request_body
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.trajectories.contracts import CollectionConfig
from tests.task_curation.test_behavioral_contract import add_alternative, add_preservation, ref
from tests.task_curation.test_behavioral_contract import answers as answers
from tests.task_curation.test_behavioral_contract import contract as contract
from tests.task_curation.test_behavioral_contract import sources as sources


@pytest.fixture
def coverage():
    return {
        "required_behaviors_covered": "pass",
        "reason": "The equality rejects a wrong label",
        "requirement_findings": [
            {
                "requirement_index": 0,
                "classification": "required",
                "issue_evidence": ref(),
                "reason": "Explicit return value",
                "properties": [
                    {
                        "property": "Expected label",
                        "status": "covered",
                        "issue_evidence": ref(),
                        "test_evidence": [ref("test_file_0", 2, 2)],
                        "invalid_implementation": {
                            "implementation": "Return a different label",
                            "violates_required_property": True,
                            "passes_all_current_tests": "no",
                            "test_evidence": ref("test_file_0", 2, 2),
                            "trace": "The equality assertion fails",
                        },
                    }
                ],
            }
        ],
        "additional_gaps": [],
        "unassessed_properties": [],
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "passes",
        "uncertain",
        "nonviolating",
        "gap",
        "additional",
        "unassessed",
        "overall",
        "classification",
    ],
)
def test_independent_coverage_vetoes_overall_pass(sources, coverage, mutation):
    finding = coverage["requirement_findings"][0]
    prop = finding["properties"][0]
    example = prop["invalid_implementation"]
    if mutation == "passes":
        example["passes_all_current_tests"] = "yes"
    elif mutation == "uncertain":
        example["passes_all_current_tests"] = "uncertain"
    elif mutation == "nonviolating":
        example["violates_required_property"] = False
    elif mutation == "gap":
        prop["status"] = "gap"
    elif mutation == "additional":
        coverage["additional_gaps"] = ["A specified error case is unchecked"]
    elif mutation == "unassessed":
        coverage["unassessed_properties"] = ["Return type"]
    elif mutation == "overall":
        coverage["required_behaviors_covered"] = "uncertain"
    elif mutation == "classification":
        finding["classification"] = "uncertain"
    _, passed = audit_coverage(
        json.dumps(coverage), behavioral_catalog(sources[0], sources[1], {}, {}), 1
    )
    assert passed is (mutation == "none")


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "index",
        "empty",
        "support",
        "failure",
        "source",
        "range",
        "hint_properties",
    ],
)
def test_coverage_rejects_incomplete_or_unbound_evidence(sources, coverage, mutation):
    finding = coverage["requirement_findings"][0]
    prop = finding["properties"][0]
    if mutation == "missing":
        coverage["requirement_findings"] = []
    elif mutation == "duplicate":
        coverage["requirement_findings"].append(deepcopy(finding))
    elif mutation == "index":
        finding["requirement_index"] = 1
    elif mutation == "empty":
        finding["properties"] = []
    elif mutation == "support":
        prop["test_evidence"] = []
    elif mutation == "failure":
        prop["invalid_implementation"]["test_evidence"] = None
    elif mutation == "source":
        prop["issue_evidence"] = ref("test_file_0")
    elif mutation == "range":
        prop["test_evidence"] = [ref("test_file_0", 3, 3)]
    elif mutation == "hint_properties":
        finding["classification"] = "not_requirement"
    with pytest.raises(TechnicalFailure):
        audit_coverage(json.dumps(coverage), behavioral_catalog(sources[0], sources[1], {}, {}), 1)


def test_fallible_interpretation_can_be_groundedly_reclassified(sources, coverage):
    coverage["requirement_findings"][0].update(classification="not_requirement", properties=[])
    assert audit_coverage(
        json.dumps(coverage), behavioral_catalog(sources[0], sources[1], {}, {}), 1
    )[1]


@pytest.mark.parametrize("mutation", ["valid", "source", "range", "index", "count"])
def test_decoding_schema_binds_sources_ranges_and_requirement_count(sources, coverage, mutation):
    schema = coverage_schema(behavioral_catalog(sources[0], sources[1], {}, {}), 1)
    finding = coverage["requirement_findings"][0]
    if mutation == "source":
        finding["issue_evidence"] = ref("gold")
    elif mutation == "range":
        finding["issue_evidence"] = ref("issue", 2, 2)
    elif mutation == "index":
        finding["requirement_index"] = 1
    elif mutation == "count":
        coverage["requirement_findings"] = []
    if mutation == "valid":
        jsonschema.validate(coverage, schema)
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(coverage, schema)


def build(kind, sources, contract, profile):
    task, tests = sources
    return messages(
        kind,
        task,
        task,
        "policy",
        protocol=profile,
        test_files=tests,
        production_files={"label.py": "def label():\n    return 'PRIVATE_REFERENCE'\n"},
        base_production_files={},
        base_test_files={},
        issue_contract=contract,
        verdict={"reason": "OLD_VERDICT_SENTINEL"},
    )


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "preservation", "test_alignment", "judge", "repair"]
)
def test_existing_stage_wires_remain_identical(sources, contract, kind):
    old = build(kind, sources, contract, "bounded_repair_v11")
    new = build(kind, sources, contract, "required_coverage_v12")
    assert old == new
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    assert request_body(config, old, kind, "bounded_repair_v11") == request_body(
        config, new, kind, "required_coverage_v12"
    )


def test_coverage_is_source_only_lossless_and_wire_bound(sources, contract):
    request = build("test_coverage", sources, contract, "required_coverage_v12")
    payload = json.loads(request[1]["content"])
    assert "PRIVATE_REFERENCE" not in request[1]["content"]
    assert "OLD_VERDICT_SENTINEL" not in request[1]["content"]
    assert "judge_verdict" not in payload
    assert payload["issue_only_observable_requirements"] == ["Return the label"]
    assert (
        "".join(row[1] for row in payload["candidate_evidence"]["test_file_0"]["lines"])
        == sources[1]["tests/test_label.py"]
    )
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    assert (
        request_body(config, request, "test_coverage", "required_coverage_v12")["response_format"][
            "json_schema"
        ]["schema"]
        == payload["output_schema"]
    )
    payload["output_schema"]["properties"]["requirement_findings"]["maxItems"] = 9
    request[1]["content"] = json.dumps(payload)
    with pytest.raises(TechnicalFailure, match="same supplied sources"):
        request_body(config, request, "test_coverage", "required_coverage_v12")


@pytest.mark.parametrize(
    "boundary", ["pass", "gap", "repair", "unknown", "length", "malformed", "unbound"]
)
@pytest.mark.parametrize("profile", ["required_coverage_v12", "challenge_coverage_v13"])
def test_full_http_coverage_route_preserves_costs_and_fresh_review(
    tmp_path, monkeypatch, sources, answers, coverage, boundary, profile
):
    if profile == "challenge_coverage_v13":
        from tests.task_curation.test_challenge_coverage import add_challenges

        add_challenges(coverage)
    add_alternative(answers)
    add_preservation(answers)
    answers["test_coverage"] = coverage
    snapshot = tmp_path / "base.tar"
    with tarfile.open(snapshot, "w"):
        pass
    seen = []
    coverage_calls = 0

    def respond(request):
        nonlocal coverage_calls
        body = json.loads(request.content)
        kind = body["response_format"]["json_schema"]["name"].removeprefix("task_curation_")
        payload = json.loads(body["messages"][1]["content"])
        seen.append(kind)
        assert body["chat_template_kwargs"]["thinking"] is True
        assert body["max_tokens"] == 65536
        assert body["temperature"] == 0.6
        if kind == "repair":
            assert payload["judge_verdict"]["coverage_gate_passed"] is False
            answer: dict[str, Any] = {
                "explanation": "Reject a previously unchecked wrong label",
                "possible": True,
                "issue_replacement": None,
                "test_edits": [
                    {
                        "path": "tests/test_label.py",
                        "start_line": 2,
                        "end_line": 2,
                        "reason": "Synthetic changed assertion",
                        "new_lines": [
                            "    assert missing_name() == 'ok'"
                            if boundary == "unbound"
                            else "    assert label() == 'expected'"
                        ],
                    }
                ],
            }
        else:
            assert "judge_verdict" not in payload
            assert "coverage_review" not in payload
            answer = deepcopy(answers[kind])
        if kind == "test_coverage":
            coverage_calls += 1
            assert "PRIVATE_REFERENCE" not in body["messages"][1]["content"]
            if coverage_calls == 1 and boundary in ("gap", "repair", "unbound"):
                prop = answer["requirement_findings"][0]["properties"][0]
                if profile == "challenge_coverage_v13":
                    prop["constant_from_test"] = {
                        "applicability": "applicable",
                        "source_evidence": [ref("test_file_0", 2, 2)],
                        "reason": "Synthetic passing constant challenge",
                        "candidate": deepcopy(prop["invalid_implementation"]),
                    }
                    prop["constant_from_test"]["candidate"]["passes_all_current_tests"] = "yes"
                else:
                    prop["invalid_implementation"]["passes_all_current_tests"] = "yes"
            if boundary == "unknown":
                raise httpx.ReadTimeout("synthetic interruption", request=request)
        jsonschema.validate(answer, body["response_format"]["json_schema"]["schema"])
        truncated = kind == "test_coverage" and boundary == "length"
        content = "{" if kind == "test_coverage" and boundary == "malformed" else json.dumps(answer)
        return httpx.Response(
            200,
            json={
                "id": f"coverage-{len(seen)}",
                "choices": [
                    {
                        "finish_reason": "length" if truncated else "stop",
                        "message": {
                            "role": "assistant",
                            "content": None if truncated else content,
                            "reasoning": "synthetic",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 65536 if truncated else 100,
                    "completion_tokens_details": {"reasoning_tokens": 65536 if truncated else 25},
                },
            },
        )

    async def captured(config, directory, request, kind, **kwargs):
        return await actual_call(
            config,
            directory,
            request,
            kind,
            **kwargs,
            transport=httpx.MockTransport(respond),
            count_tokens=lambda body: 100,
        )

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", captured)
    config = CollectionConfig(
        docker_host="unused",
        gemma_tokenizer="unused",
        teacher_tokenizer="unused",
        teacher_protocol="deepseek_vllm",
        model="deepseek-v4.1-flash-local",
        structured_output="json_schema",
        teacher_encoding_path="unused",
        teacher_encoding_sha256="a" * 64,
        planner_output_tokens=65536,
    )
    result = asyncio.run(
        curate_one(
            {
                "task_id": "synthetic",
                "task": sources[0],
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            tmp_path / "task",
            config,
            {kind: kind for kind in [*answers, "repair"]},
            int(boundary in ("repair", "unbound")),
            profile,
        )
    )
    assert result["status"] == {
        "pass": "accepted_original",
        "gap": "semantic_rejected",
        "repair": "accepted_repaired",
    }.get(boundary, "technical_failure")
    assert result["cost"]["requests"] == len(seen)
    assert result["cost"]["unknown"] == int(boundary == "unknown")
    assert result["cost"]["known_costed"] == len(seen) - int(boundary == "unknown")
    if boundary == "length":
        assert result["cost"]["completion_tokens"] == 65936
        assert result["technical_failure"]["code"] == "output_truncated"
    if boundary == "unbound":
        assert result["technical_failure"]["code"] == "repair_unresolved_global"
        assert coverage_calls == 1
    if boundary in ("pass", "repair"):
        assert result["versions"][-1]["coverage_gate_passed"] is True
        assert "test_coverage" in result["versions"][-1]["scoped_provider_answer_sha256"]
    if boundary == "repair":
        assert coverage_calls == 2
        assert result["versions"][0]["passed"] is False
        assert (tmp_path / "task/repair-bounds-1.json").exists()
        assert (tmp_path / "task/repair-static-1.json").exists()
    assert result["training_qualified"] is False
