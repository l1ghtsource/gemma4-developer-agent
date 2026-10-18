import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories import process_graph_diagnostics as subject
from gemma4_agent.trajectories.contracts import digest
from gemma4_agent.trajectories.natural import NaturalSettings


@pytest.fixture
def diagnostic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    root, output, policies = (tmp_path / name for name in ["root", "study", "policies"])
    for path in [root, output, policies]:
        path.mkdir()
    tasks = [
        {
            "instance_id": f"task-{index}",
            "repo": "new/toy",
            "base_commit": "a" * 40,
            "problem_statement": "Check the requested behavior.",
        }
        for index in range(3)
    ]
    (root / "manifest.json").write_text("{}")
    (root / "tasks.jsonl").write_text("".join(json.dumps(task) + "\n" for task in tasks))
    settings = NaturalSettings(
        public_attempts=2, attempt_seconds=1800, teaching_mode="reference_solution"
    )
    registration = {
        "scope": "quarantined_process_graph_comparison",
        "source_methods": ["joint", "process_graph_realization_v3"],
        "diagnostic_only": True,
        "training_export_authorized": False,
        "no_later_promotion": True,
        "source_completion_limit": 8192,
        "window_actions": 4,
        "maximum_windows": 15,
        "maximum_branches_per_window": 2,
        "actor_factory_completion_limit": 24576,
        "private_factory_completion_limit": 32768,
        "final_completion_reserve": 256,
        "actor_full_reference_visible": False,
        "temporary_goal_privilege_declared": True,
        "whole_window_commit": True,
        "replay_mismatch_rejects_branch": True,
        "guided_goal_scope": "every_nonfinal_guided_window_request",
        "assessment_target_binding": "exact_original_assistant_and_index_v1",
        "native_preparation_profile": "bounded_native_v1",
        "source_hashes": {
            str(root / name): digest(root / name) for name in ["manifest.json", "tasks.jsonl"]
        },
        "parent_manifest_sha256": digest(root / "manifest.json"),
        "ids": [task["instance_id"] for task in tasks[:2]],
        "workers": 2,
        "generation_settings": settings.model_dump(),
    }
    (output / "registration.json").write_text(json.dumps(registration))
    state = SimpleNamespace(
        root=root,
        output=output,
        policies=policies,
        settings=settings,
        registration=registration,
        tasks=tasks,
        sources=[],
        reviews=[],
        complete=True,
        mutate=False,
    )

    async def source(*args: Any, **kwargs: Any) -> dict[str, Any]:
        directory = args[3]
        directory.mkdir(parents=True)
        state.sources.append({"task": args[1], "settings": args[2], "kwargs": kwargs})
        result = {
            "accepted": False,
            "training_qualified": False,
            "complete_budget_native": state.complete,
        }
        if state.complete:
            (directory / "attempt-0").mkdir()
            (directory / "attempt-0/messages.json").write_text("ORIGINAL_NEW_SOURCE")
            result["first_complete_budget_native_attempt"] = 0
        return result

    async def review(*args: Any) -> dict[str, Any]:
        state.reviews.append(args)
        if state.mutate:
            (args[5] / "messages.json").write_text("CHANGED_DURING_QUALITY")
        return {"all_measured_checks_passed": True, "accepted": True, "training_qualified": True}

    monkeypatch.setattr(subject, "diagnose_guided_native_task", source)
    monkeypatch.setattr(subject, "review_fresh_variant", review)
    return state


@pytest.mark.parametrize("method", subject.PROCESS_GRAPH_METHODS)
def test_source_method_routes_are_fixed_and_quality_cannot_promote_raw_outputs(
    diagnostic: SimpleNamespace,
    method: subject.ProcessGraphMethod,
) -> None:
    f = diagnostic
    result = asyncio.run(
        subject.diagnose_process_graph_quality_task(
            f.root,
            f.tasks[0],
            f.settings,
            f.output / ("artifacts/task-0__" + method),
            f.policies,
            method,
        )
    )
    assert f.sources[0]["kwargs"] == {
        "native_preparation": "bounded_native_v1",
        "source_method": method,
        "source_completion_limit": 8192,
    }
    assert f.reviews[0][6] == "all"
    assert f.reviews[0][7] == "bounded_native_v1"
    assert result["variants"][0]["all_measured_checks_passed"]
    assert not result["accepted"]
    assert not result["training_qualified"]
    assert not result["variants"][0]["accepted"]
    assert not result["variants"][0]["training_qualified"]
    assert result["full_qualification_gates_not_waived"]


def test_failed_source_leaves_replay_and_quality_unstarted_without_rescue(
    diagnostic: SimpleNamespace,
) -> None:
    f = diagnostic
    f.complete = False
    result = asyncio.run(
        subject.diagnose_process_graph_quality_task(
            f.root, f.tasks[0], f.settings, f.output / "artifacts/new-source", f.policies, "joint"
        )
    )
    assert not result["variants"][0]["started"]
    assert f.reviews == []
    assert not result["training_qualified"]


def test_quality_cannot_rewrite_the_fresh_original_source(diagnostic: SimpleNamespace) -> None:
    f = diagnostic
    f.mutate = True
    with pytest.raises(ValueError, match="changed the original source"):
        asyncio.run(
            subject.diagnose_process_graph_quality_task(
                f.root,
                f.tasks[0],
                f.settings,
                f.output / "artifacts/new-source",
                f.policies,
                "joint",
            )
        )


def test_controller_keeps_both_methods_first_source_order_and_global_worker_bound(
    diagnostic: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f = diagnostic
    methods = subject.PROCESS_GRAPH_METHODS
    f.registration["source_methods"] = list(methods)
    (f.output / "registration.json").write_text(json.dumps(f.registration))
    active = peak = 0
    seen = []

    async def collect(*args: Any) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        seen.append((args[1]["instance_id"], args[5]))
        await asyncio.sleep(0)
        active -= 1
        return {
            "instance_id": args[1]["instance_id"],
            "source_method": args[5],
            "accepted": False,
            "training_qualified": False,
        }

    monkeypatch.setattr(subject, "diagnose_process_graph_quality_task", collect)
    asyncio.run(subject.run_process_graph_quality(f.root, f.output, f.policies))
    assert peak == 2
    rows = json.loads((f.output / "outcomes.json").read_bytes())
    assert [(row["instance_id"], row["source_method"]) for row in rows] == [
        (f"task-{i}", method) for i in range(2) for method in methods
    ]
    assert len(seen) == 4
    assert all(iid != "task-2" for iid, _ in seen)
    summary = json.loads((f.output / "summary.json").read_bytes())
    assert summary["complete"]
    assert summary["training_qualified_records"] == 0
    assert summary["selected_source_completion_limit_both_methods"] == 8192
    assert not summary["equal_compute_comparison"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("workers", 3),
        ("workers", True),
        ("ids", ["task-1"]),
        ("source_methods", ["joint", "arbitrary"]),
        ("source_methods", ["joint", "process_graph_realization_v1"]),
        ("source_methods", ["joint", "process_graph_realization_v2"]),
        ("source_methods", ["process_graph_realization_v3", "online_handoff_v2"]),
        ("source_methods", ["joint", "process_graph_realization_v3", "online_handoff_v2"]),
        ("source_completion_limit", 9000),
        ("training_export_authorized", True),
    ],
)
def test_changed_registration_is_refused_before_any_source_call(
    diagnostic: SimpleNamespace, field: str, value: Any
) -> None:
    f = diagnostic
    f.registration[field] = value
    (f.output / "registration.json").write_text(json.dumps(f.registration))
    with pytest.raises(ValueError, match=r"registration|workers|source-order"):
        asyncio.run(subject.run_process_graph_quality(f.root, f.output, f.policies))
    assert f.sources == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("maximum_branches_per_window", 3),
        ("actor_factory_completion_limit", 32768),
        ("private_factory_completion_limit", 65536),
        ("window_actions", 10),
        ("maximum_windows", 100),
        ("final_completion_reserve", 0),
        ("actor_full_reference_visible", True),
        ("whole_window_commit", False),
        ("guided_goal_scope", "first_request_only"),
        ("assessment_target_binding", "flat_messages_only"),
    ],
)
def test_undeclared_search_or_actor_conditioning_is_refused_before_any_source(
    diagnostic: SimpleNamespace, field: str, value: Any
) -> None:
    f = diagnostic
    f.registration[field] = value
    (f.output / "registration.json").write_text(json.dumps(f.registration))
    with pytest.raises(ValueError, match="registration changed"):
        asyncio.run(subject.run_process_graph_quality(f.root, f.output, f.policies))
    assert not f.sources


def test_controller_cannot_resume_a_partial_or_completed_artifact_directory(
    diagnostic: SimpleNamespace,
) -> None:
    f = diagnostic
    (f.output / "artifacts").mkdir()
    with pytest.raises(ValueError, match="cannot reopen or resume"):
        asyncio.run(subject.run_process_graph_quality(f.root, f.output, f.policies))
    assert not f.sources
