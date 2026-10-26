import json
from copy import deepcopy
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from gemma4_agent.task_curation.challenge_coverage import audit_challenges, challenge_schema
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.requests import request_body
from gemma4_agent.trajectories.contracts import CollectionConfig
from tests.task_curation.test_behavioral_contract import ref
from tests.task_curation.test_coverage import build
from tests.task_curation.test_coverage import contract as contract
from tests.task_curation.test_coverage import coverage as coverage
from tests.task_curation.test_coverage import sources as sources


def add_challenges(review: dict[str, Any]) -> None:
    for finding in review["requirement_findings"]:
        for prop in finding["properties"]:
            prop["base_scenario"] = {
                "status": "unavailable",
                "baseline_evidence": None,
                "scenario": "No base context supplied",
                "required_behavior": prop["property"],
                "current_test_coverage": "not_applicable",
                "test_evidence": [],
                "reason": "Only issue and tests supplied",
            }
            for key in ("constant_from_test", "constant_from_base", "ignored_dependency_or_effect"):
                prop[key] = {
                    "applicability": "not_applicable",
                    "source_evidence": [ref()],
                    "reason": "This fixture specifies a constant label, not input dependence",
                    "candidate": None,
                }


@pytest.fixture
def challenge(coverage):
    add_challenges(coverage)
    prop = coverage["requirement_findings"][0]["properties"][0]
    prop["base_scenario"] = {
        "status": "identified",
        "baseline_evidence": ref("base_file_0"),
        "scenario": "Unchanged helper returns 2.0",
        "required_behavior": "Include 2.0",
        "current_test_coverage": "covered",
        "test_evidence": [ref("test_file_0", 2, 2)],
        "reason": "Actual base value asserted as well as changed fixture",
    }
    for key, source, value in (
        ("constant_from_test", "test_file_0", "9.9.9"),
        ("constant_from_base", "base_file_0", "2.0"),
        ("ignored_dependency_or_effect", "issue", "ignored helper"),
    ):
        prop[key] = {
            "applicability": "applicable",
            "source_evidence": [ref(source)],
            "reason": "Output must depend on the helper",
            "candidate": {
                "implementation": f"Keep required errors but return fixed {value}",
                "violates_required_property": True,
                "passes_all_current_tests": "no",
                "test_evidence": ref("test_file_0", 2, 2),
                "trace": "A distinct successful scenario fails containment",
            },
        }
    return coverage


@pytest.fixture
def catalog():
    return {
        "issue": {"kind": "issue", "lines": ["Return the helper version as a string."]},
        "base_file_0": {"kind": "base", "lines": ["def package_version(): return '2.0'"]},
        "test_file_0": {"kind": "test", "lines": ["# fixture 9.9.9", "assert version in result"]},
    }


@pytest.mark.parametrize(
    "family", ["constant_from_test", "constant_from_base", "ignored_dependency_or_effect"]
)
@pytest.mark.parametrize("outcome", ["no", "yes", "uncertain", "nonviolating", "unassessed"])
def test_each_challenge_veto_is_independent_of_initial_rejected_example(
    challenge, catalog, family, outcome
):
    entry = challenge["requirement_findings"][0]["properties"][0][family]
    if outcome == "nonviolating":
        entry["candidate"]["violates_required_property"] = False
    elif outcome == "unassessed":
        entry.update(applicability="uncertain", candidate=None)
    else:
        entry["candidate"]["passes_all_current_tests"] = outcome
    assert audit_challenges(json.dumps(challenge), catalog, 1)[1] is (outcome == "no")


@pytest.mark.parametrize("coverage_status", ["covered", "gap", "uncertain"])
def test_relevant_base_scenario_requires_current_coverage(challenge, catalog, coverage_status):
    challenge["requirement_findings"][0]["properties"][0]["base_scenario"][
        "current_test_coverage"
    ] = coverage_status
    assert audit_challenges(json.dumps(challenge), catalog, 1)[1] is (coverage_status == "covered")


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_family",
        "no_origin",
        "wrong_origin",
        "no_candidate",
        "no_failure",
        "no_base",
        "no_base_test",
        "out_of_range",
        "inapplicable_candidate",
    ],
)
def test_challenge_evidence_and_dispositions_fail_closed(challenge, catalog, mutation):
    prop = challenge["requirement_findings"][0]["properties"][0]
    entry = prop["constant_from_test"]
    if mutation == "missing_family":
        del prop["constant_from_base"]
    elif mutation == "no_origin":
        entry["source_evidence"] = []
    elif mutation == "wrong_origin":
        entry["source_evidence"] = [ref("base_file_0")]
    elif mutation == "no_candidate":
        entry["candidate"] = None
    elif mutation == "no_failure":
        entry["candidate"]["test_evidence"] = None
    elif mutation == "no_base":
        prop["base_scenario"]["baseline_evidence"] = None
    elif mutation == "no_base_test":
        prop["base_scenario"]["test_evidence"] = []
    elif mutation == "out_of_range":
        entry["source_evidence"] = [ref("test_file_0", 3, 3)]
    else:
        entry["applicability"] = "not_applicable"
    with pytest.raises((TechnicalFailure, ValidationError)):
        audit_challenges(json.dumps(challenge), catalog, 1)


@pytest.mark.parametrize("mutation", ["valid", "source", "range", "family", "base_source"])
def test_new_schema_binds_challenge_sources_and_mandatory_families(challenge, catalog, mutation):
    prop = challenge["requirement_findings"][0]["properties"][0]
    if mutation == "source":
        prop["constant_from_test"]["source_evidence"] = [ref("gold")]
    elif mutation == "range":
        prop["constant_from_test"]["source_evidence"] = [ref("test_file_0", 3, 3)]
    elif mutation == "family":
        del prop["constant_from_base"]
    elif mutation == "base_source":
        prop["base_scenario"]["baseline_evidence"] = ref("test_file_0")
    schema = challenge_schema(catalog, 1)
    if mutation == "valid":
        jsonschema.validate(challenge, schema)
    else:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(challenge, schema)


def test_grounded_inapplicability_and_fallible_requirement_interpretation(coverage, catalog):
    add_challenges(coverage)
    assert audit_challenges(json.dumps(coverage), catalog, 1)[1]
    coverage["requirement_findings"][0].update(classification="not_requirement", properties=[])
    assert audit_challenges(json.dumps(coverage), catalog, 1)[1]


def test_legacy_vetoes_are_not_lost(challenge, catalog):
    for key in ("additional_gaps", "unassessed_properties"):
        bad = deepcopy(challenge)
        bad[key] = ["Unassessed property"]
        assert not audit_challenges(json.dumps(bad), catalog, 1)[1]


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "preservation", "test_alignment", "judge", "repair"]
)
def test_six_noncoverage_wires_are_byte_identical(sources, contract, kind):
    old = build(kind, sources, contract, "required_coverage_v12")
    new = build(kind, sources, contract, "challenge_coverage_v13")
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    assert old == new
    assert request_body(config, old, kind, "required_coverage_v12") == request_body(
        config, new, kind, "challenge_coverage_v13"
    )


def test_new_review_preserves_full_source_without_prior_verdict_or_gold(sources, contract):
    old = build("test_coverage", sources, contract, "required_coverage_v12")
    new = build("test_coverage", sources, contract, "challenge_coverage_v13")
    before, after = json.loads(old[1]["content"]), json.loads(new[1]["content"])
    before.pop("output_schema")
    schema = after.pop("output_schema")
    assert before == after
    assert "PRIVATE_REFERENCE" not in new[1]["content"]
    assert "OLD_VERDICT_SENTINEL" not in new[1]["content"]
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    assert (
        request_body(config, new, "test_coverage", "challenge_coverage_v13")["response_format"][
            "json_schema"
        ]["schema"]
        == schema
    )
