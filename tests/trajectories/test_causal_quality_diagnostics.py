import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories import causal_quality_diagnostics as quality
from gemma4_agent.trajectories.contracts import CollectionConfig, digest
from gemma4_agent.trajectories.natural import NaturalSettings, public_prefix


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    root = tmp_path / "parent"
    root.mkdir()
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    (root / "config.json").write_text(config.model_dump_json())
    (root / "manifest.json").write_text("{}")
    policies = tmp_path / "policies"
    policies.mkdir()
    for name in ["natural_rollout.md", "causal_thought_retention.md"]:
        (policies / name).write_text("Original registered policy.")
    task = {
        "instance_id": "new-causal-route",
        "repo": "fixture/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Return the requested value.",
    }
    (root / "tasks.jsonl").write_text(json.dumps(task) + "\n")
    state = SimpleNamespace(
        root=root,
        policies=policies,
        task=task,
        output=tmp_path / "task",
        settings=NaturalSettings(
            teaching_mode="reference_solution",
            public_attempts=1,
            response_tokens=4096,
            attempt_seconds=1800,
        ),
        events=[],
        selection_failure=False,
        no_source=False,
        mutate_source=False,
    )

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        state.events.append("source")
        output = args[3]
        output.mkdir()
        if not state.no_source:
            source = output / "attempt-0"
            source.mkdir()
            messages = [
                *public_prefix(task, "Original registered policy."),
                {
                    "role": "assistant",
                    "reasoning_content": "Original actual thinking.",
                    "content": "Original final.",
                },
            ]
            (source / "messages.json").write_text(json.dumps(messages))
        return {
            "first_complete_budget_native_attempt": None if state.no_source else 0,
            "accepted": False,
            "training_qualified": False,
        }

    async def select(*args: Any, **kwargs: Any) -> tuple[list[dict], dict]:
        state.events.append("selection")
        directory = args[3]
        directory.mkdir()
        (directory / "retained-cost-fixture.json").write_text('{"in_memory_mock": true}')
        if state.selection_failure:
            raise ValueError("New synthetic selector failure")
        return deepcopy(args[2]), {"training_qualified": False}

    async def review(*args: Any, **kwargs: Any) -> dict[str, Any]:
        source, profile = args[5], args[6]
        state.events.append(profile)
        assert state.events.index("selection") < state.events.index(profile)
        assert kwargs["causal_selection"] == (
            state.output / "causal-selection" if profile == "causal_whole_field_v1" else None
        )
        if state.mutate_source:
            (source / "messages.json").write_text("Changed original source")
        return {
            "started": True,
            "accepted": True,
            "training_qualified": True,
            "all_measured_checks_passed": True,
        }

    monkeypatch.setattr(quality, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(quality, "select_causal_retention", select)
    monkeypatch.setattr(quality, "review_fresh_variant", review)
    return state


def run_task(fixture: SimpleNamespace) -> dict:
    return asyncio.run(
        quality.diagnose_causal_quality_task(
            fixture.root, fixture.task, fixture.settings, fixture.output, fixture.policies
        )
    )


def test_fixed_selection_precedes_both_views_and_no_measured_pass_becomes_training(
    fixture: SimpleNamespace,
) -> None:
    result = run_task(fixture)
    assert fixture.events == ["source", "selection", "all", "causal_whole_field_v1"]
    assert result["selection_fixed_before_any_projection_review"] is True
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    assert all(v["all_measured_checks_passed"] for v in result["variants"])
    assert all(
        v["accepted"] is False and v["training_qualified"] is False for v in result["variants"]
    )
    assert not list(fixture.output.rglob("sft.json"))
    with pytest.raises(ValueError, match="new source path"):
        run_task(fixture)
    assert fixture.events.count("source") == 1


def test_failed_selector_preserves_control_and_partial_cost_without_candidate_review(
    fixture: SimpleNamespace,
) -> None:
    fixture.selection_failure = True
    result = run_task(fixture)
    assert fixture.events == ["source", "selection", "all"]
    assert "selector failure" in result["selection_error"]
    assert result["variants"][0]["started"] is True
    candidate = result["variants"][1]
    assert candidate["started"] is False
    assert candidate["accepted"] is False
    assert candidate["training_qualified"] is False
    assert (fixture.output / "causal-selection/retained-cost-fixture.json").exists()


def test_no_complete_source_keeps_both_quality_denominators_unstarted(
    fixture: SimpleNamespace,
) -> None:
    fixture.no_source = True
    result = run_task(fixture)
    assert fixture.events == ["source"]
    assert [v["profile"] for v in result["variants"]] == list(quality.CAUSAL_PROFILES)
    assert all(v["started"] is False for v in result["variants"])


def test_original_source_mutation_is_not_hidden_by_quarantined_passes(
    fixture: SimpleNamespace,
) -> None:
    fixture.mutate_source = True
    with pytest.raises(ValueError, match="changed original generated artifacts"):
        run_task(fixture)


@pytest.mark.parametrize("mode", ["unassisted", "reference_localization", "reference_strategy"])
def test_other_source_profiles_refuse_before_generation(
    fixture: SimpleNamespace, mode: str
) -> None:
    fixture.settings = fixture.settings.model_copy(update={"teaching_mode": mode})
    with pytest.raises(ValueError, match=r"guided|full-reference"):
        run_task(fixture)
    assert not fixture.events


@pytest.mark.parametrize("mutation", ["export", "promotion", "profiles"])
def test_closed_comparison_registration_refuses_before_any_source(
    fixture: SimpleNamespace,
    mutation: str,
) -> None:
    output = fixture.output
    output.mkdir()
    registration = {
        "scope": "quarantined_causal_retention_comparison",
        "diagnostic_only": True,
        "training_export_authorized": False,
        "no_later_promotion": True,
        "quality_profiles": list(quality.CAUSAL_PROFILES),
    }
    if mutation == "export":
        registration["training_export_authorized"] = True
    elif mutation == "promotion":
        registration["no_later_promotion"] = False
    else:
        registration["quality_profiles"] = ["all", "arbitrary_projection"]
    (output / "registration.json").write_text(json.dumps(registration))
    with pytest.raises(ValueError, match="cannot admit training records"):
        asyncio.run(quality.run_causal_quality(fixture.root, output, fixture.policies))
    assert not fixture.events


def test_input_pin_or_cohort_change_is_not_a_source_failure(fixture: SimpleNamespace) -> None:
    output = fixture.output
    output.mkdir()
    registration = {
        "scope": "quarantined_causal_retention_comparison",
        "diagnostic_only": True,
        "training_export_authorized": False,
        "no_later_promotion": True,
        "quality_profiles": list(quality.CAUSAL_PROFILES),
        "source_hashes": {str(fixture.root / "manifest.json"): "b" * 64},
        "parent_manifest_sha256": digest(fixture.root / "manifest.json"),
    }
    (output / "registration.json").write_text(json.dumps(registration))
    with pytest.raises(ValueError, match="Pinned causal comparison source changed"):
        asyncio.run(quality.run_causal_quality(fixture.root, output, fixture.policies))
    assert not fixture.events
