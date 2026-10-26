import json

import jsonschema
import pytest
from pydantic import ValidationError

from gemma4_agent.task_curation.behavioral_contract import behavioral_catalog
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.logical_repairs import (
    LogicalLineEdit,
    LogicalLineRepair,
    derive_logical_repair,
)
from gemma4_agent.task_curation.patches import apply_patch, validated_test_patch
from gemma4_agent.task_curation.requests import messages, request_body, wire_schema
from gemma4_agent.trajectories.contracts import CollectionConfig


def proposal(lines, start=2, end=2):
    return LogicalLineRepair(
        possible=True,
        issue_replacement=None,
        explanation="Synthetic behavioral edit",
        test_edits=[
            LogicalLineEdit(
                path="tests/test_x.py",
                start_line=start,
                end_line=end,
                new_lines=lines,
                reason="Exercise the requested behavior",
            )
        ],
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("terminated", [True, False])
def test_logical_lines_preserve_splice_and_eof(newline, terminated):
    original = newline.join(["def test_x():", "    x = 1", "    assert x == 1"])
    if terminated:
        original += newline
    patch = validated_test_patch({"tests/test_x.py": original}, {})
    _, derived, changes = derive_logical_repair(
        "issue", patch, {}, proposal(["    x = 2", "    x -= 1"])
    )
    result = apply_patch(derived, {})["tests/test_x.py"]
    assert result == original.replace("    x = 1", "    x = 2" + newline + "    x -= 1")
    assert changes[0]["new"] == "    x = 2" + newline + "    x -= 1" + newline
    assert changes[0]["new_lines"] == ["    x = 2", "    x -= 1"]
    _, derived, _ = derive_logical_repair(
        "issue", patch, {}, proposal(["    assert x in [1]"], 3, 3)
    )
    assert apply_patch(derived, {})["tests/test_x.py"].endswith(newline) == terminated


def test_deletion_blank_lines_and_original_coordinates():
    original = "def test_x():\n    extra = 1\n    assert True\n"
    patch = validated_test_patch({"tests/test_x.py": original}, {})
    repair = proposal([])
    repair.test_edits.append(proposal(["", "    assert 1 == 1"], 3, 3).test_edits[0])
    _, derived, _ = derive_logical_repair("issue", patch, {}, repair)
    assert apply_patch(derived, {})["tests/test_x.py"] == "def test_x():\n\n    assert 1 == 1\n"


@pytest.mark.parametrize("line", ["x\ny", "x\ry", "x\r\ny"])
def test_embedded_line_endings_refused(line):
    with pytest.raises(ValidationError, match="newline"):
        proposal([line])


@pytest.mark.parametrize("mutation", ["syntax", "overlap", "outside"])
def test_invalid_proposals_never_repaired(mutation):
    patch = validated_test_patch({"tests/test_x.py": "def test_x():\n    assert True\n"}, {})
    repair = proposal(["    assert ("] if mutation == "syntax" else ["    assert 1"])
    if mutation == "overlap":
        repair.test_edits.append(repair.test_edits[0])
    if mutation == "outside":
        repair.test_edits[0].path = "outside.py"
    with pytest.raises((TechnicalFailure, ValueError)) as error:
        derive_logical_repair("issue", patch, {}, repair)
    if mutation == "syntax":
        assert isinstance(error.value, TechnicalFailure)
        assert error.value.code == "repair_python_syntax"


@pytest.fixture
def context():
    base = "def value():\n    return 'old'\n"
    updated = "def value():\n    return 'new'\n"
    patch = "--- a/value.py\n+++ b/value.py\n@@ -1,2 +1,2 @@\n def value():\n-    return 'old'\n+    return 'new'\n"
    tests = {"tests/test_x.py": "def test_x():\n    assert value() == 'new'\n"}
    task = {
        "repo": "synthetic/x",
        "base_commit": "a" * 40,
        "problem_statement": "Return new.\nKeep the interface.\n",
        "patch": patch,
        "test_patch": validated_test_patch(tests, {}),
    }
    return task, {
        "test_files": tests,
        "production_files": {"value.py": updated},
        "base_production_files": {"value.py": base},
        "base_test_files": {},
        "issue_contract": {"requirements": [{"behavior": "Return new"}]},
    }


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "judge", "test_alignment", "repair"]
)
def test_exact_schema_matches_wire_for_each_new_route(context, kind):
    task, args = context
    request = messages(kind, task, task, "policy", protocol="robust_source_v7", **args)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    body = request_body(config, request, kind, "robust_source_v7")
    assert (
        body["response_format"]["json_schema"]["schema"]
        == json.loads(request[1]["content"])["output_schema"]
    )
    assert body["temperature"] == 0.6
    payload = json.loads(request[1]["content"])
    payload["output_schema"] = {}
    request[1]["content"] = json.dumps(payload)
    with pytest.raises(TechnicalFailure, match="same supplied sources"):
        request_body(config, request, kind, "robust_source_v7")


def test_repair_source_encoding_is_lossless_and_tampering_refused(context):
    task, args = context
    request = messages("repair", task, task, "policy", protocol="robust_source_v7", **args)
    payload = json.loads(request[1]["content"])
    assert "original_reference_post_patch_files" not in payload
    bases = {
        v["path"]: "".join(text for _, text in v["lines"])
        for k, v in payload["candidate_evidence"].items()
        if k.startswith("base_production_")
    }
    assert apply_patch(payload["production_patch"], bases) == args["production_files"]
    old = json.loads(
        messages("repair", task, task, "policy", protocol="source_bound_behavioral_v6", **args)[1][
            "content"
        ]
    )
    assert old["original_reference_post_patch_files"] == args["production_files"]
    args["production_files"]["value.py"] = "changed"
    with pytest.raises(TechnicalFailure, match="Reference source differs"):
        messages("repair", task, task, "policy", protocol="robust_source_v7", **args)


@pytest.mark.parametrize(
    ("source", "end"), [("issue", 3), ("test_file_0", 3), ("base_production_0", 3)]
)
def test_coordinates_bound_to_each_actual_source(context, source, end):
    task, args = context
    catalog = behavioral_catalog(task, args["test_files"], args["base_production_files"], {})
    schema = wire_schema("test_alignment", "robust_source_v7", catalog)
    finding_schema = {"$defs": schema["$defs"], "$ref": "#/$defs/AnalyzedTestRequirement"}
    value = {
        "requirement": "behavior",
        "test_evidence": {"source": "test_file_0", "start_line": 1, "end_line": 2},
        "basis": "logical_implication",
        "support_evidence": {"source": "issue", "start_line": 1, "end_line": 2},
        "reason": "grounded",
        "alternative_correct_implementation": None,
        "alternative_analysis": {
            "candidate_implementation": "public alternative",
            "preserves_required_behavior": True,
            "preserves_existing_public_contract": True,
            "fails_this_requirement": False,
            "explanation": "passes",
        },
    }
    jsonschema.validate(value, finding_schema)
    if source == "test_file_0":
        value["test_evidence"]["end_line"] = end
    else:
        value["support_evidence"] = {"source": source, "start_line": 1, "end_line": end}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, finding_schema)


@pytest.mark.parametrize("basis", ["issue", "base_contract", "logical_implication"])
def test_supported_finding_requires_nonnull_evidence(context, basis):
    task, args = context
    catalog = behavioral_catalog(task, args["test_files"], args["base_production_files"], {})
    schema = wire_schema("test_alignment", "robust_source_v7", catalog)
    variants = schema["$defs"]["AnalyzedTestRequirement"]["anyOf"]
    node = next(v for v in variants if basis in v["properties"]["basis"]["enum"])
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(None, node["properties"]["support_evidence"])


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "judge", "test_alignment", "repair"]
)
def test_compact_profile_changes_only_repair_json_whitespace(context, kind):
    from gemma4_agent.task_curation.protocol import validate_protocol

    task, args = context
    task["problem_statement"] += 'Preserve spaces, : separators, quotes " and Ω.\r\n'
    args["verdict"] = {"reason": 'Literal ": " and ", " remain source data.'}
    old = messages(kind, task, task, "policy", protocol="robust_source_v7", **args)
    new = messages(kind, task, task, "policy", protocol="compact_repair_v8", **args)
    assert validate_protocol("compact_repair_v8") == "compact_repair_v8"
    assert new[0] == old[0]
    assert json.loads(new[1]["content"]) == json.loads(old[1]["content"])
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    old_body = request_body(config, old, kind, "robust_source_v7")
    new_body = request_body(config, new, kind, "compact_repair_v8")
    assert new_body | {"messages": old} == old_body
    if kind == "repair":
        assert len(new[1]["content"]) < len(old[1]["content"])
        assert new_body["messages"][1]["content"] == json.dumps(
            json.loads(old[1]["content"]), ensure_ascii=False, separators=(",", ":")
        )
    else:
        assert new == old


def test_compact_profile_keeps_schema_and_reference_tamper_refusals(context):
    task, args = context
    request = messages("repair", task, task, "policy", protocol="compact_repair_v8", **args)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    payload = json.loads(request[1]["content"])
    payload["output_schema"] = {}
    request[1]["content"] = json.dumps(payload, separators=(",", ":"))
    with pytest.raises(TechnicalFailure, match="same supplied sources"):
        request_body(config, request, "repair", "compact_repair_v8")
    args["production_files"]["value.py"] = "changed"
    with pytest.raises(TechnicalFailure, match="Reference source differs"):
        messages("repair", task, task, "policy", protocol="compact_repair_v8", **args)


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "judge", "test_alignment", "repair"]
)
def test_preserved_profile_compacts_full_sources_without_changing_parsed_data(context, kind):
    task, args = context
    task["problem_statement"] += 'Keep : literal, commas, "quotes", Ω and CRLF.\r\n'
    old = messages(kind, task, task, "policy", protocol="compact_repair_v8", **args)
    new = messages(kind, task, task, "policy", protocol="preserved_issue_v9", **args)
    old_payload, new_payload = [json.loads(row[1]["content"]) for row in (old, new)]
    old_schema = old_payload.pop("output_schema")
    new_schema = new_payload.pop("output_schema")
    assert old_payload == new_payload
    if kind != "judge":
        assert old_schema == new_schema
    else:
        assert set(new_schema["properties"]) == {"reference_patch_matches_issue"}
    assert new[1]["content"] == json.dumps(
        new_payload | {"output_schema": new_schema}, ensure_ascii=False, separators=(",", ":")
    )
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    body = request_body(config, new, kind, "preserved_issue_v9")
    assert body["response_format"]["json_schema"]["schema"] == new_schema
    assert body["temperature"] == 0.6
    if kind != "repair":
        assert len(new[1]["content"]) < len(old[1]["content"])


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "judge", "test_alignment", "repair", "preservation"]
)
def test_static_repair_profile_preserves_all_six_request_bytes(context, kind):
    task, args = context
    old = messages(kind, task, task, "policy", protocol="preserved_issue_v9", **args)
    new = messages(kind, task, task, "policy", protocol="static_repair_v10", **args)
    assert old == new
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    assert request_body(config, old, kind, "preserved_issue_v9") == request_body(
        config, new, kind, "static_repair_v10"
    )


@pytest.mark.parametrize(
    "kind", ["specification", "disclosure", "judge", "test_alignment", "repair", "preservation"]
)
def test_bounded_profile_changes_only_repair_structure_and_policy(context, kind):
    task, args = context
    task["problem_statement"] += 'Preserve Ω, literal "reason", indentation and CRLF.\r\n'
    old = messages(kind, task, task, "policy", protocol="static_repair_v10", **args)
    new = messages(kind, task, task, "policy", protocol="bounded_repair_v11", **args)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    old_body = request_body(config, old, kind, "static_repair_v10")
    new_body = request_body(config, new, kind, "bounded_repair_v11")
    if kind != "repair":
        assert new == old
        assert new_body == old_body
        return
    old_payload, new_payload = [json.loads(row[1]["content"]) for row in (old, new)]
    old_schema = old_payload.pop("output_schema")
    new_schema = new_payload.pop("output_schema")
    assert old_payload == new_payload
    assert new[0]["content"].startswith(old[0]["content"] + "\n")
    assert "finite small-repair output budget" in new[0]["content"]
    assert new_schema != old_schema
    assert "maxItems" not in old_schema["properties"]["test_edits"]
    assert new_body["response_format"]["json_schema"]["schema"] == new_schema
    for key in set(new_body) - {"messages", "response_format"}:
        assert new_body[key] == old_body[key]
    payload = json.loads(new[1]["content"])
    payload["output_schema"]["properties"]["test_edits"]["maxItems"] += 1
    new[1]["content"] = json.dumps(payload)
    with pytest.raises(TechnicalFailure, match="same supplied sources"):
        request_body(config, new, kind, "bounded_repair_v11")
