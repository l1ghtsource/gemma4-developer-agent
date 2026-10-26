import json
from copy import deepcopy

import jsonschema
import pytest
from pydantic import ValidationError

from gemma4_agent.task_curation.bounded_repairs import (
    BoundedLineRepair,
    audit_bounded_repair,
    bounded_repair_schema,
    repair_limits,
)
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.logical_repairs import derive_logical_repair
from gemma4_agent.task_curation.patches import apply_patch, validated_test_patch


def catalog(files):
    return {p: {"kind": "test", "path": p, "lines": s.splitlines()} for p, s in files.items()}


def proposal(lines=None, path="tests/test_x.py", start=2, end=2):
    return {
        "explanation": "Change the requested assertion",
        "possible": True,
        "issue_replacement": None,
        "test_edits": [
            {
                "reason": "Exercise the public behavior",
                "path": path,
                "start_line": start,
                "end_line": end,
                "new_lines": ["    assert 2 == 2"] if lines is None else lines,
            }
        ],
    }


@pytest.fixture
def files():
    return {"tests/test_x.py": "def test_x():\n    assert True\n"}


@pytest.mark.parametrize(("length", "cap"), [(2, 32), (20, 40), (300, 512)])
def test_replacement_budget_exact_boundary_and_overflow(length, cap):
    files = {"tests/test_x.py": "pass\n" * length}
    schema = bounded_repair_schema(catalog(files))
    value = proposal(["pass"] * cap)
    jsonschema.validate(value, schema)
    audit_bounded_repair(BoundedLineRepair.model_validate(value), files)
    value["test_edits"][0]["new_lines"].append("pass")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, schema)
    if cap == 512:
        with pytest.raises(ValidationError):
            BoundedLineRepair.model_validate(value)
    else:
        with pytest.raises(TechnicalFailure, match="source-bound"):
            audit_bounded_repair(BoundedLineRepair.model_validate(value), files)


@pytest.mark.parametrize("mutation", ["path", "outside", "reverse", "too_many"])
def test_runtime_rejects_invalid_edits_without_trusting_provider_schema(files, mutation):
    value = proposal()
    edit = value["test_edits"][0]
    if mutation == "path":
        edit["path"] = "tests/other.py"
    elif mutation == "outside":
        edit["end_line"] = 3
    elif mutation == "reverse":
        edit["end_line"] = 1
    else:
        value["test_edits"] *= 3
    with pytest.raises(TechnicalFailure) as error:
        audit_bounded_repair(BoundedLineRepair.model_validate(value), files)
    assert error.value.code == "repair_output_bounds"
    # Range ordering remains a deterministic check; the schema bounds each coordinate.
    if mutation != "reverse":
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(value, bounded_repair_schema(catalog(files)))


def test_total_edit_cap_and_distinct_per_file_bounds():
    files = {"tests/test_x.py": "pass\n" * 40, "tests/test_y.py": "pass\n"}
    schema = bounded_repair_schema(catalog(files))
    value = proposal()
    value["test_edits"] *= 32
    jsonschema.validate(value, schema)
    value["test_edits"].append(deepcopy(value["test_edits"][0]))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, schema)
    with pytest.raises(ValidationError):
        BoundedLineRepair.model_validate(value)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(proposal(path="tests/test_y.py"), schema)


@pytest.mark.parametrize(
    "path",
    ["tests/conftest.py", "tests/setup.py", "tests/sitecustomize.py", "src/x.py", "tests/x.txt"],
)
def test_unsupported_files_do_not_become_editable(path):
    files = {path: "pass\n"}
    assert repair_limits(catalog(files)) == {}
    schema = bounded_repair_schema(catalog(files))
    value = proposal(path=path, start=1, end=1)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, schema)
    value["test_edits"] = []
    value["issue_replacement"] = "A clarified issue"
    jsonschema.validate(value, schema)
    assert (
        audit_bounded_repair(BoundedLineRepair.model_validate(value), files)["maximum_edits"] == 0
    )


def test_empty_file_has_no_inclusive_range_and_duplicate_path_is_refused():
    assert repair_limits(catalog({"tests/test_empty.py": ""})) == {}
    entry = catalog({"tests/test_x.py": "pass\n"})["tests/test_x.py"]
    with pytest.raises(ValueError, match="Duplicate"):
        repair_limits({"a": entry, "b": entry})


def test_rationale_precedes_code_in_schema_and_canonical_json(files):
    schema = bounded_repair_schema(catalog(files))
    value = BoundedLineRepair.model_validate(proposal()).model_dump()
    assert (
        list(value)
        == schema["required"]
        == ["explanation", "possible", "issue_replacement", "test_edits"]
    )
    branch = schema["properties"]["test_edits"]["items"]["anyOf"][0]
    assert (
        list(value["test_edits"][0])
        == branch["required"]
        == ["reason", "path", "start_line", "end_line", "new_lines"]
    )
    assert json.loads(json.dumps(value)) == value


@pytest.mark.parametrize("lines", [["x\ny"], ["x\ry"]])
def test_multiline_strings_are_not_silently_split(lines):
    with pytest.raises(ValidationError, match="newline"):
        BoundedLineRepair.model_validate(proposal(lines))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_bounded_conversion_preserves_splice_provenance_and_original_base(newline):
    original = newline.join(["def test_x():", "    assert True", "    assert 1"])
    files = {"tests/test_x.py": original}
    value = BoundedLineRepair.model_validate(proposal())
    audit_bounded_repair(value, files)
    patch = validated_test_patch(files, {})
    _, derived, edits = derive_logical_repair("issue", patch, {}, value.logical_repair())
    assert apply_patch(derived, {})["tests/test_x.py"] == original.replace(
        "    assert True", "    assert 2 == 2"
    )
    assert edits[0]["new_lines"] == value.test_edits[0].new_lines
    assert edits[0]["old"] == "    assert True" + newline
    assert edits[0]["new"] == "    assert 2 == 2" + newline


@pytest.mark.parametrize("defect", ["overlap", "syntax"])
def test_budget_is_not_a_waiver_of_existing_validation(files, defect):
    value = proposal(["    reason:"] if defect == "syntax" else None)
    if defect == "overlap":
        value["test_edits"] *= 2
    repair = BoundedLineRepair.model_validate(value)
    audit_bounded_repair(repair, files)
    with pytest.raises((TechnicalFailure, ValueError)) as error:
        derive_logical_repair("issue", validated_test_patch(files, {}), {}, repair.logical_repair())
    if defect == "syntax":
        assert isinstance(error.value, TechnicalFailure)
        assert error.value.code == "repair_python_syntax"
