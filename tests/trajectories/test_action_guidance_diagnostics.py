import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories import action_guidance_diagnostics as subject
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
        "scope": "quarantined_prospective_action_guidance_comparison",
        "source_methods": ["joint", "prospective_action_guidance_v1"],
        "guide_completion_limit": 16384,
        "guide_response_tokens": 2048,
        "guide_call_limit": 60,
        "diagnostic_only": True,
        "training_export_authorized": False,
        "no_later_promotion": True,
        "source_completion_limit": 8192,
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


@pytest.mark.parametrize(
    "method",
    [
        "joint",
        "prospective_action_guidance_v1",
        "bound_action_guidance_v1",
        "json_action_guidance_v1",
    ],
)
def test_source_method_routes_are_fixed_and_quality_cannot_promote_raw_outputs(
    diagnostic: SimpleNamespace,
    method: subject.ActionGuidanceMethod,
) -> None:
    f = diagnostic
    result = asyncio.run(
        subject.diagnose_action_guidance_quality_task(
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
        subject.diagnose_action_guidance_quality_task(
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
            subject.diagnose_action_guidance_quality_task(
                f.root,
                f.tasks[0],
                f.settings,
                f.output / "artifacts/new-source",
                f.policies,
                "joint",
            )
        )


@pytest.mark.parametrize(
    "methods",
    [
        subject.ACTION_GUIDANCE_METHODS,
        subject.BOUND_ACTION_GUIDANCE_METHODS,
        subject.JSON_ACTION_GUIDANCE_METHODS,
    ],
)
def test_controller_keeps_both_methods_first_source_order_and_global_worker_bound(
    diagnostic: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    methods: tuple[subject.ActionGuidanceMethod, ...],
) -> None:
    f = diagnostic
    bound = methods == subject.BOUND_ACTION_GUIDANCE_METHODS
    json_wire = methods == subject.JSON_ACTION_GUIDANCE_METHODS
    if json_wire:
        f.registration.update(
            scope="quarantined_json_action_guidance_comparison",
            actor_action_binding="json_proposal_or_read_v1",
            guide_response_format="original_sdk_json_schema_v1",
            actor_response_format="current_proposal_or_public_read_json_schema_v1",
            native_reasoning_only=True,
            structural_wire_projection_declared=True,
        )
    if bound:
        f.registration.update(
            scope="quarantined_bound_action_guidance_comparison",
            actor_action_binding="current_proposal_v1",
            guide_tool_choice="required_strict",
            actor_tool_choice="named_strict_bound",
        )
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

    monkeypatch.setattr(subject, "diagnose_action_guidance_quality_task", collect)
    asyncio.run(
        subject.run_action_guidance_quality(
            f.root,
            f.output,
            f.policies,
            action_binding="json_proposal_or_read_v1"
            if json_wire
            else "current_proposal_v1"
            if bound
            else "advisory",
        )
    )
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
    assert summary["actor_completion_limit_both_methods"] == 8192


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("workers", 3),
        ("workers", True),
        ("ids", ["task-1"]),
        ("source_methods", ["joint", "arbitrary"]),
        ("source_methods", ["online_handoff_v1", "online_handoff_v2"]),
        ("source_methods", ["joint", "online_handoff_v1", "online_handoff_v2"]),
        ("source_completion_limit", 9000),
        ("guide_completion_limit", 20000),
        ("guide_response_tokens", 8192),
        ("guide_call_limit", 61),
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
        asyncio.run(subject.run_action_guidance_quality(f.root, f.output, f.policies))
    assert f.sources == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("actor_action_binding", "current_proposal_v1"),
        ("guide_response_format", "auto"),
        ("actor_response_format", "auto"),
        ("native_reasoning_only", False),
        ("structural_wire_projection_declared", False),
        ("source_methods", ["joint", "bound_action_guidance_v1"]),
    ],
)
def test_json_controller_refuses_an_undeclared_wire_or_reasoning_projection(
    diagnostic: SimpleNamespace,
    field: str,
    value: Any,
) -> None:
    f = diagnostic
    f.registration.update(
        scope="quarantined_json_action_guidance_comparison",
        source_methods=list(subject.JSON_ACTION_GUIDANCE_METHODS),
        actor_action_binding="json_proposal_or_read_v1",
        guide_response_format="original_sdk_json_schema_v1",
        actor_response_format="current_proposal_or_public_read_json_schema_v1",
        native_reasoning_only=True,
        structural_wire_projection_declared=True,
    )
    f.registration[field] = value
    (f.output / "registration.json").write_text(json.dumps(f.registration))
    with pytest.raises(ValueError, match="registration"):
        asyncio.run(
            subject.run_action_guidance_quality(
                f.root, f.output, f.policies, action_binding="json_proposal_or_read_v1"
            )
        )
    assert f.sources == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("actor_action_binding", "advisory"),
        ("guide_tool_choice", "auto"),
        ("actor_tool_choice", "auto"),
        ("source_methods", ["joint", "prospective_action_guidance_v1"]),
        ("scope", "quarantined_prospective_action_guidance_comparison"),
    ],
)
def test_bound_controller_cannot_relax_its_wire_or_mix_in_the_advisory_profile(
    diagnostic: SimpleNamespace, field: str, value: Any
) -> None:
    f = diagnostic
    f.registration.update(
        scope="quarantined_bound_action_guidance_comparison",
        source_methods=list(subject.BOUND_ACTION_GUIDANCE_METHODS),
        actor_action_binding="current_proposal_v1",
        guide_tool_choice="required_strict",
        actor_tool_choice="named_strict_bound",
    )
    f.registration[field] = value
    (f.output / "registration.json").write_text(json.dumps(f.registration))
    with pytest.raises(ValueError, match="registration"):
        asyncio.run(
            subject.run_action_guidance_quality(
                f.root, f.output, f.policies, action_binding="current_proposal_v1"
            )
        )
    assert f.sources == []
