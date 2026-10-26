import asyncio
import json
import tarfile
from copy import deepcopy

import pytest

from gemma4_agent.task_curation.contracts import audit_verdict, identity, sha_file
from gemma4_agent.task_curation.evidence import CHECKS, evidence_catalog, resolve_verdict
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.issue_contract import IssueContract, audit_issue_contract
from gemma4_agent.task_curation.line_repairs import LineEdit, LineRepair, derive_line_repair
from gemma4_agent.task_curation.patches import apply_patch, validated_test_patch
from gemma4_agent.task_curation.requests import messages, wire_schema
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.trajectories.contracts import CollectionConfig


@pytest.fixture
def contract():
    return {
        "status": "sufficient",
        "reason": "Explicit observable behavior",
        "requirements": [
            {
                "behavior": "Return the requested label",
                "evidence": {"source": "issue", "start_line": 1, "end_line": 1},
            }
        ],
        "implementation_hints": [],
        "missing_context": [],
    }


@pytest.fixture
def task():
    return {
        "repo": "synthetic/project",
        "base_commit": "a" * 40,
        "problem_statement": "Return the requested label.\n",
        "patch": "PRIVATE_PRODUCTION",
        "test_patch": "assert actual == expected\n",
    }


@pytest.fixture
def verdict():
    check = {
        "status": "pass",
        "reason": "synthetic comparison",
        "issue_evidence": {"source": "issue", "start_line": 1, "end_line": 1},
        "test_evidence": {"source": "test_patch", "start_line": 1, "end_line": 1},
    }
    return {
        **{key: deepcopy(check) for key in CHECKS},
        "requested_behaviors": ["label"],
        "unsupported_test_requirements": [],
    }


def test_specification_has_no_patch_test_candidate_or_verdict(task):
    changed = {**task, "problem_statement": "PRIVATE_REPAIR"}
    request = messages(
        "specification",
        task,
        changed,
        "policy",
        verdict={"reason": "PRIVATE_VERDICT"},
        production_files={"x": "PRIVATE_SOURCE"},
        test_files={"t": "PRIVATE_TEST"},
        protocol="source_contract_v3",
    )
    payload = json.loads(request[1]["content"])
    assert set(payload) == {"repository", "original_issue", "output_schema"}
    assert payload["original_issue"] == [[1, task["problem_statement"]]]
    assert "PRIVATE_" not in request[1]["content"]


def test_rejudge_keeps_original_contract_but_not_old_verdict(task, contract):
    request = messages(
        "judge",
        task,
        task,
        "policy",
        verdict={"secret": "old verdict"},
        issue_contract=contract,
        protocol="source_contract_v3",
    )
    payload = json.loads(request[1]["content"])
    assert payload["original_issue_contract_before_patch_and_test_exposure"] == contract
    assert "judge_verdict" not in payload
    assert payload["production_patch"] == task["patch"]


@pytest.mark.parametrize("mutation", ["missing_context", "no_requirements", "insufficient"])
def test_specification_holds_without_sufficient_supported_requirements(task, contract, mutation):
    if mutation == "missing_context":
        contract["missing_context"] = ["Linked migration contents were not supplied"]
    elif mutation == "no_requirements":
        contract["requirements"] = []
    else:
        contract["status"] = "insufficient"
    assert not audit_issue_contract(
        IssueContract.model_validate(contract), task["problem_statement"]
    )


@pytest.mark.parametrize(
    "ref",
    [
        {"source": "test_patch", "start_line": 1, "end_line": 1},
        {"source": "issue", "start_line": 1, "end_line": 2},
    ],
)
def test_contract_cannot_cite_unseen_sources_or_lines(task, contract, ref):
    contract["requirements"][0]["evidence"] = ref
    with pytest.raises(TechnicalFailure, match="coordinates"):
        audit_issue_contract(IssueContract.model_validate(contract), task["problem_statement"])


def test_existing_41_line_evidence_is_valid(task, verdict):
    task["problem_statement"] = "A real requirement.\r\n" * 41
    for name in CHECKS:
        verdict[name]["issue_evidence"]["end_line"] = 41
    result = resolve_verdict(json.dumps(verdict), evidence_catalog(task, None))
    assert result.tests_match_issue.issue_quote == task["problem_statement"]
    assert audit_verdict(result, task["problem_statement"], task["test_patch"])


def test_contradictory_pass_with_unsupported_requirement_never_exports(task, verdict):
    verdict["unsupported_test_requirements"] = ["Unrequested private helper signature"]
    result = resolve_verdict(json.dumps(verdict), evidence_catalog(task, None))
    assert result.tests_match_issue.status == "pass"
    assert not audit_verdict(result, task["problem_statement"], task["test_patch"])


@pytest.fixture
def repeated_file():
    return "def test_first():\n    assert value() == 1\n\ndef test_second():\n    assert value() == 1\n"


def repair_for(edits):
    return LineRepair(
        possible=True,
        issue_replacement=None,
        test_edits=edits,
        explanation="Align the specified regression only",
    )


def edit(start, end, new, path="tests/test_value.py"):
    return LineEdit(path=path, start_line=start, end_line=end, new=new, reason="specified behavior")


def test_only_selected_duplicate_block_changes(repeated_file):
    patch = validated_test_patch({"tests/test_value.py": repeated_file}, {})
    _, derived, changes = derive_line_repair(
        "issue", patch, {}, repair_for([edit(5, 5, "    assert value() == 2\n")])
    )
    actual = apply_patch(derived, {})["tests/test_value.py"]
    assert actual == repeated_file.replace(
        "def test_second():\n    assert value() == 1", "def test_second():\n    assert value() == 2"
    )
    assert changes[0]["old"] == "    assert value() == 1\n"
    assert len(changes[0]["current_file_sha256"]) == 64


def test_multiple_edits_use_pre_edit_coordinates(repeated_file):
    patch = validated_test_patch({"tests/test_value.py": repeated_file}, {})
    _, derived, _ = derive_line_repair(
        "issue",
        patch,
        {},
        repair_for(
            [
                edit(5, 5, "    assert value() == 3\n"),
                edit(2, 2, "    result = value()\n    assert result == 2\n"),
            ]
        ),
    )
    actual = apply_patch(derived, {})["tests/test_value.py"]
    assert actual == (
        "def test_first():\n    result = value()\n    assert result == 2\n\n"
        "def test_second():\n    assert value() == 3\n"
    )


@pytest.mark.parametrize(
    "edits",
    [
        [edit(2, 3, "    assert value() == 2\n"), edit(3, 3, "\n")],
        [edit(6, 6, "assert value()\n")],
        [edit(2, 2, "    assert value() == 1\n")],
        [edit(2, 2, "    assert value() == 2\n", "src/value.py")],
        [edit(2, 2, "    assert value() == 2\n", "../tests/test_value.py")],
    ],
)
def test_invalid_ranges_paths_or_noop_refused(repeated_file, edits):
    patch = validated_test_patch({"tests/test_value.py": repeated_file}, {})
    with pytest.raises(ValueError, match=r"Overlapping|Unchanged|outside|Unsafe"):
        derive_line_repair("issue", patch, {}, repair_for(edits))


def test_crlf_and_unchanged_base_bytes_survive_line_repair(repeated_file):
    base = repeated_file.replace("\n", "\r\n")
    current = base.replace("== 1", "== 2")
    bases = {"tests/test_value.py": base}
    patch = validated_test_patch({"tests/test_value.py": current}, bases)
    _, derived, _ = derive_line_repair(
        "issue", patch, bases, repair_for([edit(5, 5, "    assert value() == 3\r\n")])
    )
    assert apply_patch(derived, bases)["tests/test_value.py"] == current.replace(
        "def test_second():\r\n    assert value() == 2",
        "def test_second():\r\n    assert value() == 3",
    )


def test_protocol_uses_new_repair_wire_without_changing_old_wire():
    assert "LineEdit" in wire_schema("repair", "source_contract_v3")["$defs"]
    assert "LineEdit" not in wire_schema("repair", "bounded_evidence_v2")["$defs"]


@pytest.mark.parametrize("sufficient", [True, False])
def test_route_specifies_before_judging_and_holds_missing_context(
    tmp_path, monkeypatch, task, contract, verdict, sufficient
):
    seen = []
    if not sufficient:
        contract["missing_context"] = ["Missing reproduction contents"]

    async def respond(config, directory, request, kind, **kwargs):
        seen.append((kind, json.loads(request[1]["content"])))
        return json.dumps(contract if kind == "specification" else verdict)

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    result = asyncio.run(
        curate_one(
            {"task_id": "mock", "task": task, "provenance": {}},
            tmp_path / "task",
            config,
            {"judge": "j", "repair": "r", "specification": "s"},
            0,
            "source_contract_v3",
        )
    )
    assert result["status"] == ("accepted_original" if sufficient else "issue_context_insufficient")
    assert [row[0] for row in seen] == (
        ["specification", "judge"] if sufficient else ["specification"]
    )
    assert result["issue_contract_sha256"] == identity(contract)
    assert result["training_qualified"] is False
    assert (tmp_path / "task/final_task.json").exists() is sufficient


@pytest.mark.parametrize("protocol", ["source_contract_v3", "scoped_contract_v4"])
def test_full_line_repair_route_rejudges_sources_and_invalidates_labels(
    tmp_path, monkeypatch, task, contract, verdict, repeated_file, protocol
):
    snapshot = tmp_path / "base.tar"
    with tarfile.open(snapshot, "w"):
        pass
    task["test_patch"] = validated_test_patch({"tests/test_value.py": repeated_file}, {})
    task["FAIL_TO_PASS"] = ["old-private-test-id"]
    seen = []
    failed = deepcopy(verdict)
    failed["unsupported_test_requirements"] = ["Second test expects an unspecified constant"]
    proposal = repair_for([edit(5, 5, "    assert value() == 2\n")]).model_dump()
    answers = [contract, failed, proposal, verdict]
    if protocol == "scoped_contract_v4":
        disclosure = {
            "status": "pass",
            "reason": "Only the current issue was inspected",
            "issue_evidence": {"source": "issue", "start_line": 1, "end_line": 1},
        }
        answers = [
            contract,
            disclosure,
            {k: v for k, v in failed.items() if k != "no_solution_disclosure"},
            proposal,
            disclosure,
            {k: v for k, v in verdict.items() if k != "no_solution_disclosure"},
        ]

    async def respond(config, directory, request, kind, **kwargs):
        seen.append((kind, json.loads(request[1]["content"])))
        return json.dumps(answers[len(seen) - 1])

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    result = asyncio.run(
        curate_one(
            {
                "task_id": "mock",
                "task": task,
                "provenance": {},
                "snapshot": str(snapshot),
                "snapshot_sha256": sha_file(snapshot),
            },
            tmp_path / "task",
            config,
            {"judge": "j", "repair": "r", "specification": "s", "disclosure": "d"},
            1,
            protocol,
        )
    )
    assert result["status"] == "accepted_repaired"
    filtered = [row for row in seen if row[0] != "disclosure"]
    assert [row[0] for row in filtered] == ["specification", "judge", "repair", "judge"]
    assert "judge_verdict" in filtered[2][1]
    assert "judge_verdict" not in filtered[3][1]
    assert filtered[3][1]["original_issue_contract_before_patch_and_test_exposure"] == contract
    if protocol == "scoped_contract_v4":
        disclosures = [row[1] for row in seen if row[0] == "disclosure"]
        assert len(disclosures) == 2
        assert all(set(row) == {"candidate_issue", "output_schema"} for row in disclosures)
    repaired = apply_patch(result["final_task"]["test_patch"], {})["tests/test_value.py"]
    assert repaired.endswith("    assert value() == 2\n")
    assert "FAIL_TO_PASS" not in result["final_task"]
    assert result["original_transition_labels"]["FAIL_TO_PASS"] == ["old-private-test-id"]
    assert result["final_task"]["patch"] == task["patch"]
    assert result["native_revalidated"] is False
    assert result["test_transition_rederivation_required"] is True


def test_disclosure_request_contains_current_issue_only(task, contract):
    original = {**task, "problem_statement": "PRIVATE_REMOVED_RECIPE"}
    req = messages(
        "disclosure",
        original,
        task,
        "policy",
        protocol="scoped_contract_v4",
        issue_contract=contract,
        verdict={"private": "PRIVATE_DECISION"},
        test_files={"t": "PRIVATE_TEST"},
        production_files={"p": "PRIVATE_GOLD"},
    )
    payload = json.loads(req[1]["content"])
    assert set(payload) == {"candidate_issue", "output_schema"}
    assert payload["candidate_issue"] == [[1, task["problem_statement"]]]
    assert "PRIVATE_" not in req[1]["content"]
    assert "no_solution_disclosure" not in wire_schema("judge", "scoped_contract_v4")["properties"]


@pytest.mark.parametrize("status", ["pass", "fail", "uncertain"])
def test_scoped_route_preserves_separate_disclosure_veto(
    tmp_path, monkeypatch, task, contract, verdict, status
):
    seen = []
    disclosure = {
        "status": status,
        "reason": "Synthetic candidate-only assessment",
        "issue_evidence": {"source": "issue", "start_line": 1, "end_line": 1},
    }
    alignment = {k: v for k, v in verdict.items() if k != "no_solution_disclosure"}
    answers = {"specification": contract, "disclosure": disclosure, "judge": alignment}

    async def respond(config, directory, request, kind, **kwargs):
        seen.append(kind)
        return json.dumps(answers[kind])

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", respond)
    config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", teacher_tokenizer="unused"
    )
    result = asyncio.run(
        curate_one(
            {"task_id": "mock", "task": task, "provenance": {}},
            tmp_path / "task",
            config,
            {"judge": "j", "repair": "r", "specification": "s", "disclosure": "d"},
            0,
            "scoped_contract_v4",
        )
    )
    assert result["status"] == ("accepted_original" if status == "pass" else "semantic_rejected")
    assert seen == ["specification", "disclosure", "judge"]
    assert result["versions"][0]["verdict"]["no_solution_disclosure"]["status"] == status
    assert set(result["versions"][0]["scoped_provider_answer_sha256"]) == {
        "disclosure",
        "alignment",
    }
