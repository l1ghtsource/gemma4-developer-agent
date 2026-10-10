import json
from pathlib import Path

import pytest

from gemma4_agent.evaluation.development_study import study_candidate, validate_probe
from scripts.runtime.research_state import tree_digest


@pytest.fixture
def registered(tmp_path: Path) -> tuple[Path, dict]:
    run = tmp_path / "experiments/2026-10-09_001_fixture"
    submission = run / "config/submission"
    submission.mkdir(parents=True)
    (submission / "agent.yaml").write_text("frozen package\n")
    digest = tree_digest(submission)
    (run / "run.json").write_text(json.dumps({"candidate_sha256": digest}))
    (run / "metrics.json").write_text(json.dumps({"status": "done"}))
    (run / "config/candidate_source.json").write_text(
        json.dumps({"method": "baseline", "variant": "guarded", "single_change": "original"})
    )
    return tmp_path, {
        "method": "baseline",
        "variant": "guarded",
        "candidate_run": run.name,
        "candidate_sha256": digest,
    }


def test_followup_copies_exact_package_and_keeps_original_inputs(registered: tuple) -> None:
    root, item = registered
    original = root / "experiments" / item["candidate_run"]
    before = (original / "config/candidate_source.json").read_bytes()
    result = study_candidate(root, item, root / "followup")
    assert tree_digest(result) == item["candidate_sha256"]
    assert (original / "config/candidate_source.json").read_bytes() == before
    metadata = json.loads((result.parent / "candidate_source.json").read_text())
    assert metadata["parent_exp"] == original.name


@pytest.mark.parametrize("changed", ["package", "digest", "status", "identity"])
def test_followup_rejects_mutation_or_incomplete_parent(registered: tuple, changed: str) -> None:
    root, item = registered
    original = root / "experiments" / item["candidate_run"]
    if changed == "package":
        (original / "config/submission/agent.yaml").write_text("changed\n")
    elif changed == "digest":
        item["candidate_sha256"] = "wrong"
    elif changed == "status":
        (original / "metrics.json").write_text(json.dumps({"status": "running"}))
    else:
        item["variant"] = "different"
    with pytest.raises(
        ValueError, match=r"digest mismatch|complete candidate|method/variant mismatch"
    ):
        study_candidate(root, item, root / "followup")


def test_prepared_package_uses_its_frozen_bytes_not_the_current_builder(registered: tuple) -> None:
    root, item = registered
    registered_run = root / "experiments" / item.pop("candidate_run")
    prepared = root / ".runtime/diagnostics/prepared"
    import shutil

    shutil.copytree(registered_run / "config", prepared)
    metadata = json.loads((prepared / "candidate_source.json").read_text())
    metadata["candidate_sha256"] = item["candidate_sha256"]
    (prepared / "candidate_source.json").write_text(json.dumps(metadata))
    item["candidate_directory"] = str(prepared.relative_to(root))
    result = study_candidate(root, item, root / "result")
    assert tree_digest(result) == item["candidate_sha256"]
    (prepared / "submission/agent.yaml").write_text("unexpected mutation")
    with pytest.raises(ValueError, match="digest mismatch"):
        study_candidate(root, item, root / "mutated")


@pytest.fixture
def compatible_probe(tmp_path: Path) -> Path:
    metadata = tmp_path / "config/candidate_source.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"stage_sampling": {}}))
    fixture = tmp_path / "config/evaluator-fixture/tasks.jsonl"
    fixture.parent.mkdir()
    fixture.write_text(
        json.dumps(
            {"instance_id": "fixture", "problem_statement": "Preserve the boundary value 7349."}
        )
        + "\n"
    )
    (tmp_path / "config/submission").mkdir()
    case = tmp_path / "artifacts/fixture"
    (case / "evaluator/traces").mkdir(parents=True)
    (case / "observation.json").write_text(
        json.dumps({"resolved": True, "l4_clock_complete": True, "http_sampling_errors": []})
    )
    (case / "http_requests.jsonl").write_text(
        json.dumps(
            {
                "request_kind": "agent",
                "sampling_role": "main",
                "request": {
                    "messages": [
                        {"role": "system", "content": 'Your internal name is "repair".'},
                        {"role": "user", "content": "Preserve the boundary value 7349."},
                    ],
                    "tools": [{"function": {"name": "run_command"}}],
                },
            }
        )
        + "\n"
    )
    (case / "evaluator/traces/trace_fixture.json").write_text(json.dumps({"steps": []}))
    return tmp_path


def test_resolved_probe_still_requires_declared_thought_history_execution(
    compatible_probe: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.evaluation import thought_history_probe

    (compatible_probe / "config/candidate_source.json").write_text(
        json.dumps(
            {"compatibility_requirements": {"thought_history_omitted": {"thinking_budget": 4096}}}
        )
    )

    def reject(case: Path, budget: int) -> None:
        assert case == compatible_probe / "artifacts/fixture"
        assert budget == 4096
        raise ValueError("Thought history mechanism not yet verified")

    monkeypatch.setattr(thought_history_probe, "validate_thought_history", reject)
    with pytest.raises(ValueError, match="Thought history mechanism not yet verified"):
        validate_probe(compatible_probe, "fixture")


@pytest.mark.parametrize("defect", [None, "duplicate_issue", "missing_hints", "duplicate_hints"])
def test_single_payload_gate_requires_full_unique_user_delivery(
    compatible_probe: Path, defect: str | None
) -> None:
    metadata = compatible_probe / "config/candidate_source.json"
    metadata.write_text(json.dumps({"compatibility_requirements": {"single_user_payload": True}}))
    task_path = compatible_probe / "config/evaluator-fixture/tasks.jsonl"
    task = json.loads(task_path.read_text())
    task["hints_text"] = "Preserve the second public caller."
    task_path.write_text(json.dumps(task) + "\n")
    path = compatible_probe / "artifacts/fixture/http_requests.jsonl"
    row = json.loads(path.read_text())
    messages = row["request"]["messages"]
    if defect != "missing_hints":
        messages[1]["content"] += "\n" + task["hints_text"]
    if defect == "duplicate_issue":
        messages[0]["content"] += "\n" + task["problem_statement"]
    elif defect == "duplicate_hints":
        messages[0]["content"] += "\n" + task["hints_text"]
    path.write_text(json.dumps(row) + "\n")
    if defect is None:
        validate_probe(compatible_probe, "fixture")
        result = json.loads(
            (compatible_probe / "artifacts/fixture/context_integrity.json").read_text()
        )
        assert result["single_user_payload_by_stage"]["repair"]["hints"] == {"system": 0, "user": 1}
    else:
        with pytest.raises(ValueError, match="one complete SDK user copy"):
            validate_probe(compatible_probe, "fixture")


@pytest.mark.parametrize("delivery", ["user", "system", "duplicate", "missing"])
def test_staged_issue_gate_rejects_duplication_without_dropping_the_issue(
    compatible_probe: Path, delivery: str
) -> None:
    (compatible_probe / "config/candidate_source.json").write_text(
        json.dumps({"compatibility_requirements": {"single_stage_issue": True}})
    )
    path = compatible_probe / "artifacts/fixture/http_requests.jsonl"
    row = json.loads(path.read_text())
    messages = row["request"]["messages"]
    issue = messages[1]["content"]
    if delivery in {"system", "duplicate"}:
        messages[0]["content"] += "\n" + issue
    if delivery in {"system", "missing"}:
        messages[1]["content"] = "Continue the next stage."
    path.write_text(json.dumps(row) + "\n")
    if delivery in {"duplicate", "missing"}:
        with pytest.raises(ValueError, match=r"one complete issue copy|Issue missing"):
            validate_probe(compatible_probe, "fixture")
    else:
        validate_probe(compatible_probe, "fixture")
        proof = json.loads(
            (compatible_probe / "artifacts/fixture/context_integrity.json").read_text()
        )
        assert sum(proof["single_user_payload_by_stage"]["repair"]["issue"].values()) == 1


@pytest.mark.parametrize("defect", [None, "missing_edit", "extra_skill"])
def test_stock_tools_probe_checks_effective_schemas(
    compatible_probe: Path, defect: str | None
) -> None:
    from gemma4_agent.harnesses.candidates import BASIC_TOOLS

    (compatible_probe / "config/candidate_source.json").write_text(
        json.dumps({"compatibility_requirements": {"stock_workspace_only": True}})
    )
    path = compatible_probe / "artifacts/fixture/http_requests.jsonl"
    row = json.loads(path.read_text())
    names = [name for name in BASIC_TOOLS if defect != "missing_edit" or name != "edit_file"]
    if defect == "extra_skill":
        names.append("run_skill_script")
    row["request"]["tools"] = [{"function": {"name": name}} for name in names]
    path.write_text(json.dumps(row) + "\n")
    if defect is None:
        validate_probe(compatible_probe, "fixture")
    else:
        with pytest.raises(ValueError, match="Stock workspace schemas differ"):
            validate_probe(compatible_probe, "fixture")


@pytest.mark.parametrize("defect", [None, "wrong_script", "task_args", "repeat"])
def test_bootstrap_probe_rejects_attempts_to_solve_the_task(
    compatible_probe: Path, defect: str | None
) -> None:
    (compatible_probe / "config/candidate_source.json").write_text(
        json.dumps({"stage_sampling": {"bootstrap": {}}})
    )
    args = {"skill_name": "command-workbench", "file_path": "scripts/bootstrap.py"}
    if defect == "wrong_script":
        args["file_path"] = "scripts/run_command.py"
    if defect == "task_args":
        args["positional_args"] = ["grep -n named_function source.py"]
    steps = [
        {
            "tool_calls": [
                {
                    "tool_call_id": str(i),
                    "function_name": "run_skill_script",
                    "arguments": args,
                    "extra": {"author": "workspace_bootstrap"},
                }
            ]
        }
        for i in range(5 if defect == "repeat" else 1)
    ]
    (compatible_probe / "artifacts/fixture/evaluator/traces/trace_fixture.json").write_text(
        json.dumps({"steps": steps})
    )
    if defect is None:
        validate_probe(compatible_probe, "fixture")
    else:
        with pytest.raises(ValueError, match="Bootstrap continued task work"):
            validate_probe(compatible_probe, "fixture")


@pytest.mark.parametrize("submissions", [0, 1, 2])
def test_finisher_probe_requires_the_stage_not_only_a_recovered_passing_diff(
    compatible_probe: Path, submissions: int
) -> None:
    tmp_path = compatible_probe
    (tmp_path / "config/candidate_source.json").write_text(
        json.dumps({"stage_sampling": {"finish": {}}})
    )
    case = tmp_path / "artifacts/fixture"
    steps = [
        {
            "tool_calls": [
                {
                    "tool_call_id": str(n),
                    "function_name": "submit_patch",
                    "arguments": {},
                    "extra": {"author": "patch_finisher"},
                }
            ]
        }
        for n in range(submissions)
    ]
    (case / "evaluator/traces/trace_fixture.json").write_text(json.dumps({"steps": steps}))
    if submissions == 1:
        validate_probe(tmp_path, "fixture")
    else:
        with pytest.raises(ValueError, match="exactly once"):
            validate_probe(tmp_path, "fixture")


@pytest.mark.parametrize("defect", ["repair_issue", "planner_report", "workspace_tools", None])
@pytest.mark.parametrize("planner_role", ["query_plan", "main"])
def test_passing_probe_checks_independent_repair_context_and_state_handoff(
    compatible_probe: Path, defect: str | None, planner_role: str
) -> None:
    case = compatible_probe / "artifacts/fixture"
    http = case / "http_requests.jsonl"
    repair = json.loads(http.read_text())
    planner = {
        "request_kind": "agent",
        "sampling_role": planner_role,
        "request": {
            "messages": [
                {
                    "role": "system",
                    "content": 'Preserve the boundary value 7349. Your internal name is "planner".',
                },
            ]
        },
    }
    report = "Search the exact boundary implementation."
    repair["request"]["messages"] = [
        {
            "role": "system",
            "content": (
                'Your internal name is "repair". '
                + ("" if defect == "repair_issue" else "Preserve the boundary value 7349. ")
                + ("" if defect == "planner_report" else report)
            ),
        }
    ]
    if defect == "workspace_tools":
        repair["request"]["tools"] = []
    http.write_text(json.dumps(planner) + "\n" + json.dumps(repair) + "\n")
    (compatible_probe / "config/submission/planner.yaml").write_text(
        "name: planner\noutput_key: query_plan\n"
    )
    (case / "evaluator/traces/trace_fixture.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "message": report,
                        "extra": {"author": "planner", "event_type": "final"},
                    },
                ]
            }
        )
    )
    if defect is None:
        validate_probe(compatible_probe, "fixture")
    else:
        with pytest.raises(ValueError, match="Compatibility context failed"):
            validate_probe(compatible_probe, "fixture")
    audit = json.loads((case / "context_integrity.json").read_text())
    assert audit["passed"] is (defect is None)


@pytest.mark.parametrize(
    "missing",
    ["bootstrap", "installation", "helper_call", "bootstrap_failed", "helper_failed", None],
)
def test_bootstrap_probe_requires_actual_installation_and_helper_execution(
    compatible_probe: Path, missing: str | None
) -> None:
    (compatible_probe / "config/candidate_source.json").write_text(
        json.dumps({"compatibility_requirements": {"bootstrap_once": True}})
    )
    steps = []
    if missing != "bootstrap":
        steps.append(
            {
                "tool_calls": [
                    {
                        "tool_call_id": "bootstrap",
                        "function_name": "run_skill_script",
                        "arguments": {
                            "skill_name": "command-workbench",
                            "file_path": "scripts/bootstrap.py",
                        },
                    }
                ],
                "observation": {
                    "content": json.dumps(
                        {
                            "status": "error" if missing == "bootstrap_failed" else "success",
                            "stdout": "failed"
                            if missing == "installation"
                            else "Installed /tmp/gemma-tools.py",
                        }
                    )
                },
            }
        )
    if missing != "helper_call":
        steps.append(
            {
                "tool_calls": [
                    {
                        "tool_call_id": "helper",
                        "function_name": "run_command",
                        "arguments": {"command": "python /tmp/gemma-tools.py open source.py 1 20"},
                    }
                ],
                "observation": {
                    "content": json.dumps(
                        {"exit_code": 1 if missing == "helper_failed" else 0, "stdout": "source"}
                    )
                },
            }
        )
    (compatible_probe / "artifacts/fixture/evaluator/traces/trace_fixture.json").write_text(
        json.dumps({"steps": steps})
    )
    if missing is None:
        validate_probe(compatible_probe, "fixture")
    else:
        with pytest.raises(ValueError, match="not installed once and executed"):
            validate_probe(compatible_probe, "fixture")


@pytest.mark.parametrize("edit", ["read_only", "rejected", "applied"])
def test_staged_helper_probe_requires_an_applied_guarded_edit(
    compatible_probe: Path, edit: str
) -> None:
    (compatible_probe / "config/candidate_source.json").write_text(
        json.dumps({"compatibility_requirements": {"bootstrap_once": True, "guarded_edit": True}})
    )
    steps = [
        {
            "tool_calls": [
                {
                    "tool_call_id": "bootstrap",
                    "function_name": "run_skill_script",
                    "arguments": {
                        "skill_name": "command-workbench",
                        "file_path": "scripts/bootstrap.py",
                    },
                }
            ],
            "observation": {
                "content": json.dumps(
                    {"status": "success", "stdout": "Installed /tmp/gemma-tools.py"}
                )
            },
        },
        {
            "tool_calls": [
                {
                    "tool_call_id": "helper",
                    "function_name": "run_command",
                    "arguments": {
                        "command": "python /tmp/gemma-tools.py "
                        + ("open source.py" if edit == "read_only" else "replace source.py 2 2 abc")
                    },
                }
            ],
            "observation": {
                "content": json.dumps(
                    {
                        "status": "ok",
                        "exit_code": 0,
                        "stdout": json.dumps({"changed": edit == "applied"}),
                    }
                )
            },
        },
    ]
    (compatible_probe / "artifacts/fixture/evaluator/traces/trace_fixture.json").write_text(
        json.dumps({"steps": steps})
    )
    if edit == "applied":
        validate_probe(compatible_probe, "fixture")
    else:
        with pytest.raises(ValueError, match="actual source edit"):
            validate_probe(compatible_probe, "fixture")
