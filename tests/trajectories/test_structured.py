import gzip
import json
from copy import deepcopy

import pytest

from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits
from gemma4_agent.trajectories.eligibility import eligibility_request
from gemma4_agent.trajectories.evidence_compression import (
    EvidencePlan,
    compression_lower_bound,
    evidence_request,
    required_command_overruns,
    semantic_review_request,
)
from gemma4_agent.trajectories.structured import check_structured_request, stage_response_format

PATCH = "--- a/core.py\n+++ b/core.py\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.fixture
def config():
    return CollectionConfig(
        docker_host="unix:///unused",
        gemma_tokenizer="unused",
        structured_output="json_schema",
        student=StudentLimits(tool_calls=60),
    )


def test_eligibility_schema_only_allows_real_paths_and_source_ranges(config):
    messages = eligibility_request(
        "First requirement.\nSecond requirement.", PATCH, [], "policy", citations="line_ranges"
    )
    original = deepcopy(messages)
    wire = stage_response_format(config, messages)
    assert wire["type"] == "json_schema"
    definitions = wire["json_schema"]["schema"]["$defs"]
    props = definitions["RequirementSelection"]["properties"]
    assert props["patch_paths"]["items"]["enum"] == ["core.py"]
    assert props["issue_lines"]["properties"]["last_line"]["maximum"] == 2
    for variant in definitions["RejectionSelection"]["anyOf"]:
        source = variant["properties"]["source"]["const"]
        count = 2 if source == "original_issue" else len(PATCH.splitlines())
        assert variant["properties"]["source_lines"]["properties"]["last_line"]["maximum"] == count
    assert messages == original
    old = config.model_copy(update={"structured_output": "json_object"})
    assert stage_response_format(old, messages) == {"type": "json_object"}


@pytest.fixture
def ledger():
    return [
        {
            "tool": "read_file",
            "arguments": {"filepath": "core.py"},
            "result": {"status": "ok", "content": "old", "start_line": 1, "end_line": 1},
        },
        {
            "tool": "edit_file",
            "arguments": {"filepath": "core.py", "old_string": "old", "new_string": "new"},
            "result": {"status": "ok"},
        },
        {
            "tool": "run_command",
            "arguments": {"command": "python -m pytest tests/test_core.py"},
            "result": {"status": "ok", "exit_code": 0, "stdout": "1 passed"},
        },
        {"tool": "submit_patch", "arguments": {}, "result": {"status": "ok"}},
    ]


@pytest.fixture
def alignment():
    return AlignmentDecision(
        decision="accept",
        reason="Correct public behavior",
        requirements=[
            {
                "identifier": "R1",
                "quote": "return new",
                "meaning": "Correct the return value",
                "patch_paths": ["core.py"],
            }
        ],
        unrelated_changes=[],
        check_script="",
    )


def test_compression_schema_bounds_indices_actions_and_empty_rationale(config, ledger, alignment):
    messages = evidence_request(
        "Return new.",
        {"executed_tools": ledger, "final_production_patch": PATCH},
        [],
        config.student,
        alignment,
        "policy",
        "",
        preserve_reads=True,
        require_localization=False,
    )
    wire = stage_response_format(config, messages)["json_schema"]["schema"]
    definitions = wire["$defs"]
    assert definitions["RetainedAction"]["properties"]["source_index"]["maximum"] == 3
    assert definitions["OmittedAction"]["properties"]["source_index"]["maximum"] == 3
    assert definitions["SelectedCoverage"]["properties"]["identifier"]["enum"] == ["R1"]
    assert definitions["RetainedAction"]["properties"]["analysis"]["maxLength"] == 0
    assert wire["properties"]["final"]["maxLength"] == 0
    assert wire["properties"]["retained_actions"]["maxItems"] == 60
    assert definitions["OmittedAction"]["additionalProperties"] is False


def test_omissions_schema_only_allows_optional_real_indices(config, ledger, alignment):
    ledger.insert(1, deepcopy(ledger[0]))
    messages = evidence_request(
        "Return new.",
        {"executed_tools": ledger, "final_production_patch": PATCH},
        [],
        config.student,
        alignment,
        "policy",
        "",
        preserve_reads=True,
        require_localization=False,
        retention="causal",
        selection="omissions",
    )
    wire = stage_response_format(config, messages)["json_schema"]["schema"]
    assert "retained_actions" not in wire["properties"]
    mandatory = set(json.loads(messages[1]["content"])["essential_source_indices"])
    optional = set(wire["$defs"]["OmittedAction"]["properties"]["source_index"]["enum"])
    assert mandatory.isdisjoint(optional)
    assert mandatory | optional == set(range(len(ledger)))


def test_requirement_review_schema_binds_real_ids_and_command_indices(config, ledger, alignment):
    from gemma4_agent.trajectories.contracts import CompactAction

    plan = EvidencePlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in ledger],
        source_steps=[[i] for i in range(len(ledger))],
        omissions=[],
        requirement_coverage=[
            {
                "identifier": "R1",
                "step_indices": [0, 1, 2],
                "explanation": "Visible source, edit and check support the change",
            }
        ],
    )
    messages = semantic_review_request(
        "Return new.", alignment, ledger, [], plan, "policy", require_evidence=True
    )
    wire = stage_response_format(config, messages)["json_schema"]["schema"]
    proof = wire["$defs"]["RequirementEvidence"]["properties"]
    assert proof["identifier"]["enum"] == ["R1"]
    assert proof["final_check_step"]["enum"] == [2]


def test_enumerated_review_preserves_complete_quote_pairs_and_actual_indices(
    config, ledger, alignment
):
    from gemma4_agent.trajectories.contracts import CompactAction

    alignment.requirements[0].quote = 'Expected behavior:\nReturn "new" without a fallback.'
    alignment.requirements.append(
        alignment.requirements[0].model_copy(
            update={"identifier": "R2", "quote": "Preserve the previous error message."}
        )
    )
    plan = EvidencePlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in ledger],
        source_steps=[[i] for i in range(len(ledger))],
        omissions=[],
        requirement_coverage=[
            {
                "identifier": r.identifier,
                "step_indices": [0, 1, 2],
                "explanation": "Visible source and actual behavior check cover this requirement",
            }
            for r in alignment.requirements
        ],
    )
    observations = [{"role": "tool", "content": json.dumps(row["result"])} for row in ledger]
    messages = semantic_review_request(
        "Original issue",
        alignment,
        ledger,
        observations,
        plan,
        "Review policy",
        require_evidence=True,
        index_observations=True,
        exact_quotes=True,
    )
    before = deepcopy(messages)
    selected = config.model_copy(
        update={
            "review_requirement_evidence": True,
            "review_observation_line_index": True,
            "review_quote_encoding": "schema_enum",
        }
    )
    wire = stage_response_format(selected, messages)["json_schema"]["schema"]
    variants = wire["$defs"]["RequirementEvidence"]["anyOf"]
    assert {
        (row["properties"]["identifier"]["const"], row["properties"]["issue_quote"]["const"])
        for row in variants
    } == {(r.identifier, r.quote) for r in alignment.requirements}
    for variant in variants:
        props = variant["properties"]
        assert props["command_excerpt"]["enum"] == ["step_index:2"]
        assert props["observed_excerpt"]["enum"] == ["line_index:0"]
    assert messages == before


def test_preflight_includes_final_submit_and_preserves_actual_error_recovery(ledger, alignment):
    required = compression_lower_bound(
        ledger, alignment, preserve_reads=True, require_localization=False
    )
    assert required == [0, 2, 3]
    rows = deepcopy(ledger)
    rows.insert(
        0,
        {
            "tool": "run_command",
            "arguments": {"command": "python absent.py"},
            "result": {"status": "ok", "exit_code": 1, "stdout": "", "stderr": "file missing"},
        },
    )
    assert compression_lower_bound(
        rows, alignment, preserve_reads=True, require_localization=False
    ) == list(range(5))
    with pytest.raises(ValueError, match="end with submit_patch"):
        compression_lower_bound(
            ledger[:-1], alignment, preserve_reads=True, require_localization=False
        )


def test_command_preflight_distinguishes_actual_overruns_from_unknown_and_omitted_cost(ledger):
    ledger[0]["wall_s"] = 100  # A read is not a command watchdog observation.
    ledger[2]["wall_s"] = 84.8
    assert required_command_overruns(ledger, [0, 2, 3], 60) == [
        {"source_index": 2, "wall_s": 84.8, "command": "python -m pytest tests/test_core.py"}
    ]
    assert required_command_overruns(ledger, [0, 3], 60) == []
    assert required_command_overruns(ledger, [0, 2, 3], 90) == []
    del ledger[2]["wall_s"]
    assert required_command_overruns(ledger, [0, 2, 3], 60) == []


@pytest.mark.parametrize("change", ["schema", "messages", "empty"])
def test_independent_wire_audit_rejects_schema_and_context_changes(tmp_path, config, change):
    messages = eligibility_request("Return new.", PATCH, [], "policy", citations="line_ranges")
    (tmp_path / "effective_request.json").write_text(json.dumps(messages))
    body = {"messages": messages, "response_format": stage_response_format(config, messages)}

    def write(rows):
        with gzip.open(tmp_path / "requests.jsonl.gz", "wt") as stream:
            for row in rows:
                stream.write(json.dumps({"index": 0, "request": row}) + "\n")

    write([body])
    check_structured_request(tmp_path, config)
    if change == "schema":
        body["response_format"] = {"type": "json_object"}
    elif change == "messages":
        body["messages"] = []
    write([] if change == "empty" else [body])
    with pytest.raises(ValueError, match="wire schema"):
        check_structured_request(tmp_path, config)
