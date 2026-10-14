import gzip
import json
from copy import deepcopy

import pytest

from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits
from gemma4_agent.trajectories.eligibility import eligibility_request
from gemma4_agent.trajectories.evidence_compression import (
    compression_lower_bound,
    evidence_request,
    required_command_overruns,
)
from gemma4_agent.trajectories.structured import (
    check_structured_request,
    parse_stage_record,
    stage_response_format,
)

PATCH = "--- a/core.py\n+++ b/core.py\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.mark.parametrize("control", ["\n", "\t", "\x1b"])
def test_structured_parser_preserves_literal_string_controls_and_negative_verdict(control):
    from gemma4_agent.trajectories.evidence_compression import PrefixVerdict

    text = json.dumps(
        {
            "decision": "reject",
            "uses_only_available_evidence": False,
            "no_future_observation_claims": True,
            "problems": ["Original" + control + "claim is unsupported"],
        }
    ).replace(json.dumps(control)[1:-1], control)
    parsed = parse_stage_record(PrefixVerdict, text)
    assert parsed.decision == "reject"
    assert parsed.problems == ["Original" + control + "claim is unsupported"]


@pytest.mark.parametrize(
    "text", ['{"decision": "accept"', '{"decision": accept}', '{"decision": "invalid"}']
)
def test_structured_parser_never_repairs_truncation_or_semantic_fields(text):
    from gemma4_agent.trajectories.evidence_compression import PrefixVerdict

    with pytest.raises(ValueError, match=r"Expecting|validation error"):
        parse_stage_record(PrefixVerdict, text)


def test_full_review_schema_binds_actual_numbered_tool_evidence(config):
    from gemma4_agent.trajectories.natural import review_request

    rows = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "issue"},
        {"role": "assistant", "content": "planned edit"},
        {"role": "tool", "content": "actual edit"},
        {"role": "assistant", "content": "final claim"},
    ]
    request = review_request("Fix the behavior.\nDocument it.", rows, "critic")
    props = stage_response_format(config, request)["json_schema"]["schema"]["$defs"][
        "ObligationVerdict"
    ]["properties"]
    assert props["evidence_message_indices"]["items"]["enum"] == [3]
    assert props["issue_start_line"]["maximum"] == 2
    assert "message_index" not in rows[0]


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
