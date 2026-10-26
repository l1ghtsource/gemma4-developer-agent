import gzip
import json

import pytest

from gemma4_agent.task_curation.case_costs import saved_case_costs
from gemma4_agent.task_curation.costs import saved_cost


def journal(root, *, identifier="one", usage=True, respond=True, status=200):
    stage = root / "test-coverage-0"
    stage.mkdir(parents=True)
    with gzip.open(stage / "requests.jsonl.gz", "wt") as stream:
        stream.write("{}\n")
    if respond:
        payload = {"id": identifier}
        if usage:
            payload["usage"] = {
                "prompt_tokens": 100,
                "completion_tokens": 65536,
                "completion_tokens_details": {"reasoning_tokens": 65000},
            }
        with gzip.open(stage / "provider.jsonl.gz", "wt") as stream:
            stream.write(json.dumps({"status_code": status, "response": payload}) + "\n")


def test_explicit_cases_count_nested_journals_and_inclusive_reasoning(tmp_path):
    roots = {"direct": tmp_path / "direct", "route": tmp_path / "route"}
    for name, root in roots.items():
        journal(root, identifier=name)
    result = saved_case_costs(roots, request_bounds=dict.fromkeys(roots, (1, 2)))
    assert result["requests"] == result["known_costed"] == 2
    assert result["completion_tokens"] == 131072
    assert result["reported_reasoning_tokens_included_in_completion"] == 130000
    assert result["control_accounting_passed"]
    # The historical single-task contract is unchanged; a suite is not a task.
    assert saved_cost(tmp_path)["requests"] == 0
    with pytest.raises(ValueError, match="depth"):
        saved_case_costs({"wrong": tmp_path}, request_bounds={"wrong": (1, 2)})


@pytest.mark.parametrize(
    "boundary",
    [
        "unknown",
        "uncosted",
        "non_success",
        "duplicate",
        "missing_id",
        "empty",
        "over_bound",
        "corrupt",
    ],
)
def test_failed_cases_preserve_costs_and_cannot_pass_control_accounting(tmp_path, boundary):
    roots = {"first": tmp_path / "first", "second": tmp_path / "second"}
    journal(roots["first"])
    roots["second"].mkdir()
    if boundary != "empty":
        journal(
            roots["second"],
            identifier="one"
            if boundary == "duplicate"
            else None
            if boundary == "missing_id"
            else "two",
            usage=boundary != "uncosted",
            respond=boundary != "unknown",
            status=500 if boundary == "non_success" else 200,
        )
    if boundary == "corrupt":
        (roots["second"] / "test-coverage-0/provider.jsonl.gz").write_bytes(b"broken")
    if boundary == "over_bound":
        with gzip.open(roots["second"] / "test-coverage-0/requests.jsonl.gz", "at") as stream:
            stream.write("{}\n")
    result = saved_case_costs(roots, request_bounds=dict.fromkeys(roots, (1, 1)))
    assert not result["control_accounting_passed"]
    assert result["known_costed"] >= 1
    assert result["completion_tokens"] >= 65536
    if boundary == "unknown":
        assert result["unknown"] == 1
    if boundary == "duplicate":
        assert result["duplicate_ids"] == 1
    if boundary == "empty":
        assert result["cost_complete"]
        assert not result["request_bounds_passed"]


@pytest.mark.parametrize("scope", ["duplicate", "overlap", "symlink", "empty", "bounds", "zero"])
def test_invalid_case_registration_rejected(tmp_path, scope):
    child = tmp_path / "child"
    child.mkdir()
    roots = {"a": child}
    bounds = {"a": (1, 2)}
    if scope == "empty":
        roots, bounds = {}, {}
    elif scope == "bounds":
        bounds = {"b": (1, 2)}
    elif scope == "zero":
        bounds = {"a": (0, 2)}
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(child, target_is_directory=True)
        roots["b"] = child if scope == "duplicate" else tmp_path if scope == "overlap" else alias
        bounds["b"] = (1, 2)
    with pytest.raises(ValueError, match=r"cases|bounds|roots"):
        saved_case_costs(roots, request_bounds=bounds)
