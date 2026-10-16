import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories.contracts import digest
from gemma4_agent.trajectories.natural import NaturalSettings
from scripts.trajectories import guidance_strength_diagnostics as cli


@pytest.fixture
def comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    root = tmp_path / "parent"
    root.mkdir()
    (root / "manifest.json").write_text("{}")
    tasks = [{"instance_id": "a"}, {"instance_id": "b"}]
    (root / "tasks.jsonl").write_text("\n".join(map(json.dumps, tasks)))
    output = tmp_path / "study"
    output.mkdir()
    registration = {
        "scope": "quarantined_guidance_strength_comparison",
        "diagnostic_only": True,
        "training_export_authorized": False,
        "no_later_promotion": True,
        "guidance_modes": list(cli.GUIDANCE_MODES),
        "thought_retention": "all",
        "source_hashes": {str(root / "tasks.jsonl"): digest(root / "tasks.jsonl")},
        "parent_manifest_sha256": digest(root / "manifest.json"),
        "ids": ["a", "b"],
        "workers": 2,
        "native_preparation_profile": "bounded_native_v1",
        "generation_settings": {
            mode: NaturalSettings.model_validate(
                {"teaching_mode": mode, "public_attempts": 2, "attempt_seconds": 1800}
            ).model_dump()
            for mode in cli.GUIDANCE_MODES
        },
    }
    state = SimpleNamespace(
        root=root, output=output, registration=registration, seen=[], active=0, maximum=0
    )

    async def diagnose(*args: Any, **kwargs: Any) -> dict[str, Any]:
        _, task, settings, directory, _ = args
        assert directory.parent == output / "artifacts"
        directory.mkdir(parents=True)
        state.active += 1
        state.maximum = max(state.maximum, state.active)
        state.seen.append((settings.teaching_mode, task["instance_id"]))
        await asyncio.sleep(0)
        state.active -= 1
        if settings.teaching_mode == "reference_strategy" and task["instance_id"] == "a":
            raise ValueError("Synthetic instruction refusal")
        return {
            "instance_id": task["instance_id"],
            "teaching_mode": settings.teaching_mode,
            "accepted": False,
            "training_qualified": False,
        }

    monkeypatch.setattr(cli, "diagnose_guidance_quality_task", diagnose)
    return state


def run(comparison: SimpleNamespace) -> None:
    (comparison.output / "registration.json").write_text(json.dumps(comparison.registration))
    asyncio.run(cli.run(comparison.root, comparison.output, comparison.root))


def test_failed_instruction_retains_all_task_arm_outcomes_without_promotion(
    comparison: SimpleNamespace,
) -> None:
    run(comparison)
    outcomes = json.loads((comparison.output / "outcomes.json").read_bytes())
    assert [(row["teaching_mode"], row["instance_id"]) for row in outcomes] == [
        (mode, iid) for iid in ["a", "b"] for mode in cli.GUIDANCE_MODES
    ]
    assert len(comparison.seen) == 4
    assert comparison.maximum == 2
    assert sum("error" in row for row in outcomes) == 1
    assert all(not row["accepted"] and not row["training_qualified"] for row in outcomes)
    summary = json.loads((comparison.output / "summary.json").read_bytes())
    assert summary["complete"]
    assert summary["training_qualified_records"] == 0
    assert not list(comparison.output.rglob("sft.json"))


@pytest.mark.parametrize(
    "change",
    ["export", "promotion", "omit", "workers", "ids", "mode", "unequal_settings", "source"],
)
def test_scope_or_generation_change_refuses_before_any_task_work(
    comparison: SimpleNamespace, change: str
) -> None:
    registration = comparison.registration
    if change == "export":
        registration["training_export_authorized"] = True
    elif change == "promotion":
        registration["no_later_promotion"] = False
    elif change == "omit":
        registration["thought_retention"] = "omit_private_narration_v1"
    elif change == "workers":
        registration["workers"] = 3
    elif change == "ids":
        registration["ids"] = ["a"] * 7
    elif change == "mode":
        registration["generation_settings"]["reference_strategy"]["teaching_mode"] = (
            "reference_solution"
        )
    elif change == "unequal_settings":
        registration["generation_settings"]["reference_strategy"]["response_tokens"] = 4096
    elif change == "source":
        (comparison.root / "tasks.jsonl").write_text("changed")
    with pytest.raises(ValueError, match=r"Guidance|guidance|Pinned"):
        run(comparison)
    assert not comparison.seen
