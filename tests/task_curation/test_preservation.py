import json
from copy import deepcopy

import jsonschema
import pytest
from pydantic import ValidationError

from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.preservation import (
    ReferenceOnlyVerdict,
    audit_preservation,
    preservation_payload,
)
from gemma4_agent.task_curation.requests import messages, request_body, wire_schema
from gemma4_agent.trajectories.contracts import CollectionConfig


def ref(source="issue", line=1):
    return {"source": source, "start_line": line, "end_line": line}


@pytest.fixture
def case():
    original = "Install the output.\nUse helper X; preserve atomic replacement.\n"
    current = "Install the output atomically.\n"
    contract = {
        "requirements": [
            {"behavior": "Install the output", "evidence": ref()},
            {"behavior": "Atomic replacement", "evidence": ref(line=2)},
        ]
    }
    check = {
        "status": "pass",
        "reason": "Both requirements remain explicit",
        "issue_evidence": ref(),
        "test_evidence": None,
    }
    answer = {
        "original_requirements_preserved": check,
        "requirement_findings": [
            {
                "requirement_index": i,
                "disposition": "preserved",
                "original_evidence": ref("original_issue", i + 1),
                "candidate_evidence": ref(),
                "reason": "Explicit current behavior",
            }
            for i in range(2)
        ],
        "additional_findings": [],
        "unassessed_original_requirements": [],
    }
    return original, current, contract, answer


@pytest.mark.parametrize("disposition", ["missing", "changed", "uncertain"])
def test_raw_pass_cannot_override_lost_constraint(case, disposition):
    original, _, contract, answer = case
    answer["requirement_findings"][1].update(disposition=disposition, candidate_evidence=None)
    review, passed = audit_preservation(
        json.dumps(answer), original, "Install the output.\n", contract
    )
    assert review.original_requirements_preserved.status == "pass"
    assert not passed


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "omitted",
        "changed_original",
        "old_current",
        "wrong_source",
        "missing_support",
        "test_citation",
    ],
)
def test_invalid_coverage_or_evidence_is_technical_failure(case, mutation):
    original, current, contract, answer = case
    findings = answer["requirement_findings"]
    if mutation == "duplicate":
        findings.append(deepcopy(findings[0]))
    elif mutation == "omitted":
        findings.pop()
    elif mutation == "changed_original":
        findings[1]["original_evidence"] = ref("original_issue")
    elif mutation == "old_current":
        findings[1]["candidate_evidence"] = ref(line=2)
    elif mutation == "wrong_source":
        findings[1]["candidate_evidence"] = ref("original_issue")
    elif mutation == "missing_support":
        findings[1]["candidate_evidence"] = None
    else:
        answer["original_requirements_preserved"]["test_evidence"] = ref("test_file_0")
    with pytest.raises(TechnicalFailure):
        audit_preservation(json.dumps(answer), original, current, contract)


@pytest.mark.parametrize("mutation", ["none", "hint", "additional", "unassessed"])
def test_fallible_interpretation_and_additional_requirements(case, mutation):
    original, current, contract, answer = case
    if mutation == "hint":
        contract["requirements"][1]["behavior"] = "Use helper X"
        answer["requirement_findings"][1].update(
            disposition="not_requirement",
            candidate_evidence=None,
            reason="Helper X is a proposed recipe; atomic behavior is still explicitly retained",
        )
    elif mutation == "additional":
        item = deepcopy(answer["requirement_findings"][1])
        item.pop("requirement_index")
        item.update(disposition="missing", candidate_evidence=None)
        answer["additional_findings"].append(item)
    elif mutation == "unassessed":
        answer["unassessed_original_requirements"].append("Atomic replacement")
    _, passed = audit_preservation(json.dumps(answer), original, current, contract)
    assert passed is (mutation in {"none", "hint"})


def test_reference_cannot_emit_preservation(case):
    check = case[3]["original_requirements_preserved"]
    with pytest.raises(ValidationError):
        ReferenceOnlyVerdict.model_validate(
            {"reference_patch_matches_issue": check, "original_requirements_preserved": check}
        )


@pytest.mark.parametrize(
    "mutation", ["none", "original_range", "current_range", "index", "source", "test"]
)
def test_installed_wire_schema_is_bounded_to_each_issue(case, mutation):
    original, current, contract, answer = case
    payload = preservation_payload(
        {"problem_statement": original}, {"problem_statement": current}, contract
    )
    schema = wire_schema("preservation", "preserved_issue_v9", payload["candidate_evidence"], 2)
    item = answer["requirement_findings"][0]
    if mutation == "original_range":
        item["original_evidence"]["end_line"] = 3
    elif mutation == "current_range":
        item["candidate_evidence"]["end_line"] = 2
    elif mutation == "index":
        item["requirement_index"] = 2
    elif mutation == "source":
        item["candidate_evidence"]["source"] = "original_issue"
    elif mutation == "test":
        answer["original_requirements_preserved"]["test_evidence"] = ref("test_file_0")
    if mutation == "none":
        jsonschema.validate(answer, schema)
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(answer, schema)


def test_preservation_context_is_issue_only_and_tampering_refuses(case):
    original, current, contract, _ = case
    request = messages(
        "preservation",
        {"problem_statement": original, "patch": "PRIVATE_GOLD"},
        {"problem_statement": current, "test_patch": "PRIVATE_TEST"},
        "policy",
        protocol="preserved_issue_v9",
        issue_contract=contract,
        verdict={"reason": "OLD_VERDICT"},
    )
    payload = json.loads(request[1]["content"])
    assert set(payload["candidate_evidence"]) == {"original_issue", "issue"}
    assert all(
        marker not in request[1]["content"]
        for marker in ["PRIVATE_GOLD", "PRIVATE_TEST", "OLD_VERDICT"]
    )
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    body = request_body(config, request, "preservation", "preserved_issue_v9")
    assert body["response_format"]["json_schema"]["schema"] == payload["output_schema"]
    payload["candidate_evidence"]["issue"]["lines"].append([2, "Extra line\n"])
    request[1]["content"] = json.dumps(payload)
    with pytest.raises(TechnicalFailure, match="same supplied sources"):
        request_body(config, request, "preservation", "preserved_issue_v9")
