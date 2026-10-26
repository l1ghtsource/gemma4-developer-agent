import asyncio
import json
import tarfile
from copy import deepcopy
from itertools import product
from typing import Any

import httpx
import jsonschema
import pytest
from pydantic import ValidationError

from gemma4_agent.task_curation.behavioral_contract import (
    BehavioralContract,
    audit_behavioral_contract,
    behavioral_catalog,
    resolve_behavioral_verdict,
)
from gemma4_agent.task_curation.contracts import audit_verdict, identity, sha_file
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.patches import apply_patch, validated_test_patch
from gemma4_agent.task_curation.requests import call as actual_call
from gemma4_agent.task_curation.requests import messages, request_body, wire_schema
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.trajectories.contracts import CollectionConfig


def ref(source="issue", start=1, end=1):
    return {"source": source, "start_line": start, "end_line": end}


@pytest.fixture
def contract():
    return {
        "status": "sufficient",
        "reason": "The requested result is explicit",
        "requirements": [{"behavior": "Return the label", "evidence": ref()}],
        "implementation_hints": [],
        "blocking_gaps": [],
        "nonblocking_notes": ["An optional discussion link is unavailable"],
    }


@pytest.fixture
def sources():
    tests = {"tests/test_label.py": "def test_label():\n    assert label() == 'ok'\n"}
    task = {
        "repo": "synthetic/project",
        "base_commit": "a" * 40,
        "problem_statement": "Return the label.\n",
        "patch": "--- /dev/null\n+++ b/label.py\n@@ -0,0 +1,2 @@\n+def label():\n+    return 'PRIVATE_REFERENCE'\n",
        "test_patch": validated_test_patch(tests, {}),
        "FAIL_TO_PASS": ["old-test-id"],
    }
    return task, tests


@pytest.fixture
def answers(contract):
    check = {
        "status": "pass",
        "reason": "Source-grounded",
        "issue_evidence": ref(),
        "test_evidence": None,
    }
    return {
        "specification": contract,
        "disclosure": {k: v for k, v in check.items() if k != "test_evidence"},
        "test_alignment": {
            "tests_match_issue": check | {"test_evidence": ref("test_file_0", 2, 2)},
            "requested_behaviors": ["Return the label"],
            "unsupported_test_requirements": [],
            "requirement_findings": [
                {
                    "requirement": "The result is the requested label",
                    "test_evidence": ref("test_file_0", 2, 2),
                    "basis": "issue",
                    "support_evidence": ref(),
                    "reason": "Explicit expected result",
                    "alternative_correct_implementation": None,
                }
            ],
        },
        "judge": {
            "reference_patch_matches_issue": deepcopy(check),
            "original_requirements_preserved": deepcopy(check),
        },
    }


@pytest.mark.parametrize("mutation", ["notes", "blocker", "insufficient", "empty"])
def test_nonblocking_notes_do_not_hide_genuine_gaps(contract, mutation):
    if mutation == "blocker":
        contract["blocking_gaps"] = [
            {
                "missing": "Required output",
                "why_required": "The issue requires the omitted result",
                "issue_evidence": ref(),
            }
        ]
    elif mutation == "insufficient":
        contract["status"] = "insufficient"
    elif mutation == "empty":
        contract["requirements"] = []
    assert audit_behavioral_contract(
        BehavioralContract.model_validate(contract), "Return the label.\n"
    ) is (mutation == "notes")


def test_blocker_cannot_cite_unseen_test_or_link(contract):
    contract["blocking_gaps"] = [
        {
            "missing": "Linked content",
            "why_required": "Needed",
            "issue_evidence": ref("external_link"),
        }
    ]
    with pytest.raises(TechnicalFailure, match="coordinates"):
        audit_behavioral_contract(BehavioralContract.model_validate(contract), "issue\n")


def build_request(kind, sources, contract):
    task, tests = sources
    original = task | {"problem_statement": "PRIVATE_ORIGINAL_RECIPE"}
    contract = contract | {
        "implementation_hints": [{"behavior": "PRIVATE_HINT", "evidence": ref()}]
    }
    return messages(
        kind,
        original,
        task,
        "policy",
        protocol="behavioral_contract_v5",
        test_files=tests,
        production_files={"label.py": "PRIVATE_POST_PATCH"},
        base_production_files={"label.py": "BASE_PUBLIC_API\r\n"},
        base_test_files={"tests/test_label.py": "BASE_COMPATIBILITY\r\n"},
        issue_contract=contract,
        verdict={"reason": "PRIVATE_OLD_VERDICT"},
    )


def test_test_judge_is_reference_blind_and_current_files_are_lossless(sources, contract):
    request = build_request("test_alignment", sources, contract)
    text = request[1]["content"]
    assert "PRIVATE_" not in text
    payload = json.loads(text)
    assert payload["issue_only_observable_requirements"] == ["Return the label"]
    evidence = payload["candidate_evidence"]
    assert "test_patch" not in evidence
    assert (
        "".join(line[1] for line in evidence["test_file_0"]["lines"])
        == sources[1]["tests/test_label.py"]
    )
    assert evidence["base_production_0"]["lines"] == [[1, "BASE_PUBLIC_API\r\n"]]
    assert evidence["base_test_0"]["lines"] == [[1, "BASE_COMPATIBILITY\r\n"]]
    assert "original_test_patch" not in payload


def test_reference_reviewer_cannot_see_tests_or_previous_verdict(sources, contract):
    payload = json.loads(build_request("judge", sources, contract)[1]["content"])
    assert set(payload["candidate_evidence"]) == {"issue"}
    assert "PRIVATE_POST_PATCH" in json.dumps(payload)
    assert "PRIVATE_OLD_VERDICT" not in json.dumps(payload)
    assert "test_patch" not in payload
    assert set(payload["output_schema"]["properties"]) == {
        "reference_patch_matches_issue",
        "original_requirements_preserved",
    }


def test_repair_has_only_one_current_test_view(sources, contract):
    payload = json.loads(build_request("repair", sources, contract)[1]["content"])
    assert payload["judge_verdict"] == {"reason": "PRIVATE_OLD_VERDICT"}
    assert "test_patch" not in payload["candidate_evidence"]
    assert "original_test_patch" not in payload
    assert "candidate_test_patch" not in payload
    assert "current_post_patch_test_files" not in payload
    assert "test_file_0" in payload["candidate_evidence"]


@pytest.mark.parametrize(
    "missing",
    [
        "test_files",
        "production_files",
        "base_production_files",
        "base_test_files",
        "issue_contract",
    ],
)
def test_missing_context_never_falls_back_to_diff(sources, contract, missing):
    task, tests = sources
    kwargs = {
        "test_files": tests,
        "production_files": {},
        "base_production_files": {},
        "base_test_files": {},
        "issue_contract": contract,
    }
    kwargs[missing] = None
    with pytest.raises(TechnicalFailure, match="Complete frozen"):
        messages(
            "test_alignment", task, task, "policy", protocol="behavioral_contract_v5", **kwargs
        )


def resolved(answers, sources):
    task, tests = sources
    return resolve_behavioral_verdict(
        json.dumps(answers["disclosure"]),
        json.dumps(answers["test_alignment"]),
        json.dumps(answers["judge"]),
        behavioral_catalog(task, tests, {"label.py": "Existing contract\n"}, {}),
    )[0]


@pytest.mark.parametrize(
    "mutation",
    [
        "unsupported",
        "uncertain",
        "counterexample",
        "unsupported_list",
        "disclosure",
        "reference",
        "preservation",
    ],
)
def test_each_independent_veto_prevents_false_acceptance(answers, sources, mutation):
    tests = answers["test_alignment"]
    if mutation in {"unsupported", "uncertain"}:
        tests["requirement_findings"][0]["basis"] = mutation
    elif mutation == "counterexample":
        tests["requirement_findings"][0]["alternative_correct_implementation"] = (
            "Refresh the same file in place"
        )
    elif mutation == "unsupported_list":
        tests["unsupported_test_requirements"] = ["Arbitrary exact format"]
    elif mutation == "disclosure":
        answers["disclosure"]["status"] = "fail"
    else:
        key = (
            "reference_patch_matches_issue"
            if mutation == "reference"
            else "original_requirements_preserved"
        )
        answers["judge"][key]["status"] = "uncertain"
    verdict = resolved(answers, sources)
    assert not audit_verdict(
        verdict, sources[0]["problem_statement"], sources[0]["test_patch"], sources[1]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "base_from_current",
        "missing_support",
        "wrong_test_source",
        "out_of_range",
        "reference_test_citation",
    ],
)
def test_unseen_or_wrong_source_cannot_certify_requirements(answers, sources, mutation):
    finding = answers["test_alignment"]["requirement_findings"][0]
    if mutation == "base_from_current":
        finding.update(basis="base_contract", support_evidence=ref("test_file_0"))
    elif mutation == "missing_support":
        finding["support_evidence"] = None
    elif mutation == "wrong_test_source":
        finding["test_evidence"] = ref("base_production_0")
    elif mutation == "out_of_range":
        finding["test_evidence"] = ref("test_file_0", 100, 100)
    else:
        answers["judge"]["reference_patch_matches_issue"]["test_evidence"] = ref("test_file_0")
    with pytest.raises(TechnicalFailure):
        resolved(answers, sources)


def test_source_backed_base_contract_is_allowed(answers, sources):
    answers["test_alignment"]["requirement_findings"][0].update(
        basis="base_contract", support_evidence=ref("base_production_0")
    )
    verdict = resolved(answers, sources)
    assert audit_verdict(
        verdict, sources[0]["problem_statement"], sources[0]["test_patch"], sources[1]
    )


def test_reference_schema_cannot_override_test_review(answers, sources):
    answers["judge"]["tests_match_issue"] = answers["test_alignment"]["tests_match_issue"]
    with pytest.raises(ValidationError):
        resolved(answers, sources)
    assert "missing_context" in wire_schema("specification", "scoped_contract_v4")["properties"]
    assert "blocking_gaps" not in wire_schema("specification", "scoped_contract_v4")["properties"]


@pytest.mark.parametrize(
    "protocol",
    [
        "behavioral_contract_v5",
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
    ],
)
@pytest.mark.parametrize("repair", [False, True])
def test_whole_route_binds_three_reviews_and_rejudges_fresh_sources(
    tmp_path, monkeypatch, sources, answers, repair, protocol
):
    if protocol in (
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
    ):
        add_alternative(answers)
    if protocol in ("preserved_issue_v9", "static_repair_v10", "bounded_repair_v11"):
        add_preservation(answers)
    task, _tests = sources
    snapshot = tmp_path / "base.tar"
    with tarfile.open(snapshot, "w"):
        pass
    calls = []
    proposal: dict[str, Any] = {
        "possible": True,
        "issue_replacement": None,
        "test_edits": [
            {
                "path": "tests/test_label.py",
                "start_line": 2,
                "end_line": 2,
                **(
                    {"new_lines": ["    assert label() == 'expected'"]}
                    if protocol
                    in (
                        "robust_source_v7",
                        "compact_repair_v8",
                        "preserved_issue_v9",
                        "static_repair_v10",
                        "bounded_repair_v11",
                    )
                    else {"new": "    assert label() == 'expected'\n"}
                ),
                "reason": "Use the requested behavior",
            }
        ],
        "explanation": "Synthetic repair",
    }

    async def respond(config, directory, request, kind, **kwargs):
        payload = json.loads(request[1]["content"])
        calls.append((kind, payload))
        answer: dict[str, Any] = deepcopy(proposal if kind == "repair" else answers[kind])
        if kind == "test_alignment" and repair and sum(row[0] == kind for row in calls) == 1:
            answer["requirement_findings"][0]["basis"] = "unsupported"
        return json.dumps(answer)

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    result = asyncio.run(
        curate_one(
            {
                "task_id": "synthetic",
                "task": task,
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            tmp_path / "task",
            config,
            {
                key: key
                for key in [
                    "specification",
                    "disclosure",
                    "test_alignment",
                    "judge",
                    "repair",
                    "preservation",
                ]
            },
            int(repair),
            protocol,
        )
    )
    assert result["status"] == ("accepted_repaired" if repair else "accepted_original")
    reviews = [
        "disclosure",
        *(
            ["preservation"]
            if protocol in ("preserved_issue_v9", "static_repair_v10", "bounded_repair_v11")
            else []
        ),
        "test_alignment",
        "judge",
    ]
    assert [kind for kind, _ in calls] == ["specification", *reviews] + (
        ["repair", *reviews] if repair else []
    )
    for kind, payload in calls:
        if kind != "repair":
            assert "judge_verdict" not in payload
        if kind == "test_alignment":
            assert "PRIVATE_REFERENCE" not in json.dumps(payload)
    assert set(result["versions"][-1]["scoped_provider_answer_sha256"]) == {
        "disclosure",
        "test_alignment",
        "reference",
    } | (
        {"preservation"}
        if protocol in ("preserved_issue_v9", "static_repair_v10", "bounded_repair_v11")
        else set()
    )
    assert result["final_task"]["patch"] == task["patch"]
    if repair and protocol in ("static_repair_v10", "bounded_repair_v11"):
        audit = json.loads((tmp_path / "task/repair-static-1.json").read_text())
        changes = json.loads((tmp_path / "task/changes-1.json").read_text())
        assert audit["passed"]
        assert changes["static_repair_audit_sha256"] == identity(audit)
        if protocol == "bounded_repair_v11":
            bounds = json.loads((tmp_path / "task/repair-bounds-1.json").read_text())
            assert changes["bounded_repair_audit_sha256"] == identity(bounds)
    assert result["training_qualified"] is False
    assert result["native_revalidated"] is False
    if repair:
        assert "FAIL_TO_PASS" not in result["final_task"]
        assert apply_patch(result["final_task"]["test_patch"], {})["tests/test_label.py"].endswith(
            "'expected'\n"
        )


@pytest.mark.parametrize(
    "protocol",
    [
        "behavioral_contract_v5",
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
    ],
)
@pytest.mark.parametrize(
    "boundary", ["complete", "blocker", "unsupported", "unknown", "length", "malformed"]
)
def test_http_route_keeps_thinking_failures_and_all_costs(
    tmp_path, monkeypatch, sources, answers, boundary, protocol
):
    if protocol in (
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
    ):
        add_alternative(answers)
    if protocol in ("preserved_issue_v9", "static_repair_v10", "bounded_repair_v11"):
        add_preservation(answers)
    task, _tests = sources
    snapshot = tmp_path / "base.tar"
    with tarfile.open(snapshot, "w"):
        pass
    if boundary == "blocker":
        answers["specification"]["blocking_gaps"] = [
            {
                "missing": "Output",
                "why_required": "Expected output is required",
                "issue_evidence": ref(),
            }
        ]
    if boundary == "unsupported":
        answers["test_alignment"]["requirement_findings"][0][
            "alternative_correct_implementation"
        ] = "Keep the same storage path and update its data"
    seen = []

    def respond(request):
        body = json.loads(request.content)
        kind = body["response_format"]["json_schema"]["name"].removeprefix("task_curation_")
        seen.append(kind)
        if protocol in (
            "source_bound_behavioral_v6",
            "robust_source_v7",
            "compact_repair_v8",
            "preserved_issue_v9",
            "static_repair_v10",
            "bounded_repair_v11",
        ):
            assert (
                body["response_format"]["json_schema"]["schema"]
                == json.loads(body["messages"][1]["content"])["output_schema"]
            )
            jsonschema.validate(answers[kind], body["response_format"]["json_schema"]["schema"])
        assert body["temperature"] == (
            0.6
            if protocol
            in (
                "source_bound_behavioral_v6",
                "robust_source_v7",
                "compact_repair_v8",
                "preserved_issue_v9",
                "static_repair_v10",
                "bounded_repair_v11",
            )
            else 0.1
        )
        assert body["max_tokens"] == 65536
        assert body["chat_template_kwargs"]["thinking"] is True
        if kind == "test_alignment":
            assert "PRIVATE_REFERENCE" not in body["messages"][1]["content"]
        if kind == "test_alignment" and boundary == "unknown":
            raise httpx.ReadTimeout("synthetic interrupted response", request=request)
        length = kind == "test_alignment" and boundary == "length"
        content = (
            "{"
            if kind == "test_alignment" and boundary == "malformed"
            else json.dumps(answers[kind])
        )
        return httpx.Response(
            200,
            json={
                "id": f"synthetic-{len(seen)}",
                "choices": [
                    {
                        "finish_reason": "length" if length else "stop",
                        "message": {
                            "role": "assistant",
                            "content": None if length else content,
                            "reasoning": "synthetic thinking",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 65536 if length else 100,
                    "completion_tokens_details": {"reasoning_tokens": 65536 if length else 25},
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
                "task": task,
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            tmp_path / "task",
            config,
            {key: key for key in answers},
            0,
            protocol,
        )
    )
    assert (
        result["status"]
        == {
            "complete": "accepted_original",
            "blocker": "issue_context_insufficient",
            "unsupported": "semantic_rejected",
            "unknown": "technical_failure",
            "length": "technical_failure",
            "malformed": "technical_failure",
        }[boundary]
    )
    assert result["cost"]["requests"] == len(seen)
    assert result["cost"]["unknown"] == (1 if boundary == "unknown" else 0)
    assert result["cost"]["known_costed"] == len(seen) - (1 if boundary == "unknown" else 0)
    assert result["training_qualified"] is False
    if boundary == "length":
        assert result["technical_failure"]["code"] == "output_truncated"
        assert result["cost"]["completion_tokens"] == 65736 + (
            100
            if protocol in ("preserved_issue_v9", "static_repair_v10", "bounded_repair_v11")
            else 0
        )


def add_alternative(answers, flags=(True, True, False)):
    answers["test_alignment"]["requirement_findings"][0]["alternative_analysis"] = {
        "candidate_implementation": "Update the existing storage and return its current value",
        "preserves_required_behavior": flags[0],
        "preserves_existing_public_contract": flags[1],
        "fails_this_requirement": flags[2],
        "explanation": "Synthetic explicit counterexample assessment",
    }


@pytest.mark.parametrize("flags", list(product([False, True], repeat=3)))
def test_concrete_alternative_veto_requires_both_contracts_and_failing_assertion(
    answers, sources, flags
):
    add_alternative(answers, flags)
    verdict, findings = resolve_behavioral_verdict(
        json.dumps(answers["disclosure"]),
        json.dumps(answers["test_alignment"]),
        json.dumps(answers["judge"]),
        behavioral_catalog(sources[0], sources[1], {}, {}),
        require_alternatives=True,
    )
    assert bool(verdict.unsupported_test_requirements) == all(flags)
    assert findings[0]["alternative_analysis"]["candidate_implementation"]


@pytest.mark.parametrize(
    "mutation",
    [
        "issue_alias",
        "unknown_test",
        "test_as_support",
        "base_as_test",
        "reference_test",
        "missing_analysis",
        "blocker_alias",
        "disclosure_alias",
    ],
)
def test_bound_schema_refuses_invalid_actual_source_identifiers_and_missing_analysis(
    answers, sources, mutation
):
    add_alternative(answers)
    kind = "test_alignment"
    value = answers[kind]
    finding = value["requirement_findings"][0]
    if mutation == "issue_alias":
        value["tests_match_issue"]["issue_evidence"]["source"] = "candidate_evidence.issue"
    elif mutation == "unknown_test":
        finding["test_evidence"]["source"] = "test_file_999"
    elif mutation == "test_as_support":
        finding["support_evidence"]["source"] = "test_file_0"
    elif mutation == "base_as_test":
        finding["test_evidence"]["source"] = "base_production_0"
    elif mutation == "missing_analysis":
        del finding["alternative_analysis"]
    elif mutation == "reference_test":
        kind = "judge"
        value = answers[kind]
        value["reference_patch_matches_issue"]["test_evidence"] = ref("test_file_0")
    elif mutation == "blocker_alias":
        kind = "specification"
        value = answers[kind]
        value["requirements"][0]["evidence"]["source"] = "original_issue"
    else:
        kind = "disclosure"
        value = answers[kind]
        value["issue_evidence"]["source"] = "candidate_issue"
    catalog = behavioral_catalog(sources[0], sources[1], {"label.py": "public API"}, {})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, wire_schema(kind, "source_bound_behavioral_v6", catalog))


def test_dynamic_schema_uses_all_current_files_and_base_support_without_alias_repair(
    answers, sources
):
    add_alternative(answers)
    task, tests = sources
    tests["tests/test_second.py"] = "assert public_behavior()\n"
    catalog = behavioral_catalog(task, tests, {"api.py": "public API"}, {})
    value = answers["test_alignment"]
    finding = value["requirement_findings"][0]
    finding.update(
        test_evidence=ref("test_file_1"),
        support_evidence=ref("base_production_0"),
        basis="base_contract",
    )
    jsonschema.validate(value, wire_schema("test_alignment", "source_bound_behavioral_v6", catalog))
    assert (
        "alternative_analysis"
        not in wire_schema("test_alignment", "behavioral_contract_v5")["$defs"]["TestRequirement"][
            "properties"
        ]
    )


def test_prompt_schema_and_actual_decoding_schema_must_match(answers, sources):
    task, tests = sources
    request = messages(
        "test_alignment",
        task,
        task,
        "policy",
        test_files=tests,
        production_files={},
        base_production_files={},
        base_test_files={},
        issue_contract=answers["specification"],
        protocol="source_bound_behavioral_v6",
    )
    payload = json.loads(request[1]["content"])
    payload["output_schema"] = wire_schema("test_alignment", "behavioral_contract_v5")
    request[1]["content"] = json.dumps(payload)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    with pytest.raises(TechnicalFailure, match="same supplied sources"):
        request_body(config, request, "test_alignment", "source_bound_behavioral_v6")


def add_preservation(answers):
    check = answers["judge"].pop("original_requirements_preserved")
    answers["preservation"] = {
        "original_requirements_preserved": check,
        "requirement_findings": [
            {
                "requirement_index": 0,
                "disposition": "preserved",
                "original_evidence": ref("original_issue"),
                "candidate_evidence": ref(),
                "reason": "The requested label remains explicit",
            }
        ],
        "additional_findings": [],
        "unassessed_original_requirements": [],
    }


def test_separate_missing_preservation_blocks_pass_and_reaches_repair(
    tmp_path, monkeypatch, sources, answers
):
    add_alternative(answers)
    add_preservation(answers)
    answers["preservation"]["requirement_findings"][0].update(
        disposition="missing", candidate_evidence=None
    )
    task, _ = sources
    snapshot = tmp_path / "snapshot.tar"
    with tarfile.open(snapshot, "w"):
        pass
    seen = []

    async def respond(config, directory, request, kind, **kwargs):
        payload = json.loads(request[1]["content"])
        seen.append(kind)
        if kind == "repair":
            assert payload["judge_verdict"]["preservation_gate_passed"] is False
            assert (
                payload["judge_verdict"]["preservation_review"]["requirement_findings"][0][
                    "disposition"
                ]
                == "missing"
            )
            return json.dumps(
                {
                    "possible": False,
                    "issue_replacement": None,
                    "test_edits": [],
                    "explanation": "Cannot restore from supplied context",
                }
            )
        return json.dumps(answers[kind])

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    result = asyncio.run(
        curate_one(
            {
                "task_id": "synthetic",
                "task": task,
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            tmp_path / "task",
            CollectionConfig(
                docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
            ),
            {kind: kind for kind in [*answers, "repair"]},
            1,
            "preserved_issue_v9",
        )
    )
    assert result["status"] == "repair_not_possible"
    assert result["judge_passed"] is False
    assert result["versions"][0]["passed"] is False
    assert (
        result["versions"][0]["preservation_review"]["original_requirements_preserved"]["status"]
        == "pass"
    )
    assert seen == [
        "specification",
        "disclosure",
        "preservation",
        "test_alignment",
        "judge",
        "repair",
    ]


@pytest.mark.parametrize(
    "protocol", ["preserved_issue_v9", "static_repair_v10", "bounded_repair_v11"]
)
def test_static_repair_route_stops_new_unbound_name_before_rejudge(
    tmp_path, monkeypatch, sources, answers, protocol
):
    add_alternative(answers)
    add_preservation(answers)
    task, _ = sources
    snapshot = tmp_path / "snapshot.tar"
    with tarfile.open(snapshot, "w"):
        pass
    calls = []
    proposal = {
        "possible": True,
        "issue_replacement": None,
        "test_edits": [
            {
                "path": "tests/test_label.py",
                "start_line": 2,
                "end_line": 2,
                "new_lines": ["    assert label() == 'ok' and local_path"],
                "reason": "Synthetic invalid test repair",
            }
        ],
        "explanation": "Negative boundary control",
    }

    async def respond(config, directory, request, kind, **kwargs):
        calls.append(kind)
        answer: dict[str, Any] = deepcopy(proposal if kind == "repair" else answers[kind])
        if kind == "test_alignment" and calls.count(kind) == 1:
            answer["requirement_findings"][0]["basis"] = "unsupported"
        return json.dumps(answer)

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    directory = tmp_path / "task"
    result = asyncio.run(
        curate_one(
            {
                "task_id": "synthetic",
                "task": task,
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            directory,
            CollectionConfig(
                docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
            ),
            {kind: kind for kind in [*answers, "repair"]},
            1,
            protocol,
        )
    )
    assert (directory / "repair-proposal-1.json").exists()
    if protocol in ("static_repair_v10", "bounded_repair_v11"):
        assert result["status"] == "technical_failure"
        assert result["technical_failure"]["code"] == "repair_unresolved_global"
        assert result["technical_failure"]["stage"] == "repair-1"
        report = json.loads((directory / "repair-static-1.json").read_text())
        assert [d["name"] for d in report["files"][0]["introduced_findings"]] == ["local_path"]
        assert [d["name"] for d in report["files"][0]["baseline_findings"]] == ["label"]
        assert calls == [
            "specification",
            "disclosure",
            "preservation",
            "test_alignment",
            "judge",
            "repair",
        ]
        assert not (directory / "candidate-1.json").exists()
        assert not (directory / "final_task.json").exists()
    else:
        assert result["status"] == "accepted_repaired"
        assert not (directory / "repair-static-1.json").exists()


@pytest.mark.parametrize("violation", ["too_many_lines", "wrong_path", "outside_range"])
def test_bounded_repair_http_failure_keeps_cost_and_stops_before_admission(
    tmp_path, monkeypatch, sources, answers, violation
):
    add_alternative(answers)
    add_preservation(answers)
    task, _ = sources
    snapshot = tmp_path / "snapshot.tar"
    with tarfile.open(snapshot, "w"):
        pass
    answers["test_alignment"]["requirement_findings"][0]["basis"] = "unsupported"
    answers["repair"] = {
        "explanation": "Synthetic invalid bounded output",
        "possible": True,
        "issue_replacement": None,
        "test_edits": [
            {
                "reason": "Negative budget boundary",
                "path": "tests/other.py" if violation == "wrong_path" else "tests/test_label.py",
                "start_line": 2,
                "end_line": 3 if violation == "outside_range" else 2,
                "new_lines": ["    assert True"] * (33 if violation == "too_many_lines" else 1),
            }
        ],
    }
    seen = []

    def respond(request):
        body = json.loads(request.content)
        kind = body["response_format"]["json_schema"]["name"].removeprefix("task_curation_")
        seen.append(kind)
        # Deliberately emulate a provider violating its schema; local checks must still stop it.
        return httpx.Response(
            200,
            json={
                "id": f"synthetic-bounds-{len(seen)}",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(answers[kind]),
                            "reasoning": "Synthetic costed reasoning",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 200,
                    "completion_tokens_details": {"reasoning_tokens": 50},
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
    directory = tmp_path / "task"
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
                "task": task,
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            directory,
            config,
            {kind: kind for kind in answers},
            1,
            "bounded_repair_v11",
        )
    )
    assert seen == [
        "specification",
        "disclosure",
        "preservation",
        "test_alignment",
        "judge",
        "repair",
    ]
    assert result["status"] == "technical_failure"
    assert result["technical_failure"]["code"] == "repair_output_bounds"
    assert result["technical_failure"]["stage"] == "repair-1"
    assert result["cost"]["known_costed"] == result["cost"]["requests"] == 6
    assert result["cost"]["unknown"] == 0
    assert result["cost"]["completion_tokens"] == 1200
    assert (directory / "repair-proposal-1.json").exists()
    assert not (directory / "candidate-1.json").exists()
    assert not (directory / "final_task.json").exists()
