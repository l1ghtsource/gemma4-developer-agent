import asyncio
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories import guided_quality_diagnostics as quality
from gemma4_agent.trajectories.natural import NaturalSettings


@pytest.fixture
def settings() -> NaturalSettings:
    return NaturalSettings(
        teaching_mode="reference_solution",
        public_attempts=1,
        response_tokens=4096,
        attempt_seconds=1800,
    )


@pytest.mark.parametrize("native_source", [False, True])
def test_fresh_measurement_keeps_both_views_quarantined_and_original_source_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: NaturalSettings,
    native_source: bool,
) -> None:
    seen = []
    output = tmp_path / "new-task"

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        output.mkdir()
        source = output / "attempt-0"
        source.mkdir()
        (source / "messages.json").write_text("original provider text")
        return {"first_complete_budget_native_attempt": 0} if native_source else {}

    async def review(*args: Any) -> dict[str, Any]:
        profile = args[-2]
        seen.append(profile)
        return {"profile": profile, "all_measured_checks_passed": True, "accepted": True}

    monkeypatch.setattr(quality, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(quality, "review_fresh_variant", review)
    result = asyncio.run(
        quality.diagnose_guided_quality_task(
            tmp_path, {"instance_id": "task"}, settings, output, tmp_path
        )
    )
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    assert result["no_later_promotion"] is True
    assert result["no_sft_export"] is True
    if native_source:
        assert all(value["accepted"] is False for value in result["variants"])
    assert [value["profile"] for value in result["variants"]] == list(quality.QUALITY_PROFILES)
    assert seen == (list(quality.QUALITY_PROFILES) if native_source else [])
    assert (output / "attempt-0/messages.json").read_text() == "original provider text"
    assert not list(output.rglob("sft.json"))
    if not native_source:
        assert all(not value["started"] for value in result["variants"])


def test_completed_historical_path_cannot_enter_new_diagnostic(
    tmp_path: Path, settings: NaturalSettings
) -> None:
    with pytest.raises(ValueError, match="new task path"):
        asyncio.run(
            quality.diagnose_guided_quality_task(
                tmp_path, {"instance_id": "task"}, settings, tmp_path, tmp_path
            )
        )


def test_variant_measurement_cannot_change_original_provider_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: NaturalSettings
) -> None:
    output = tmp_path / "new-task"

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        (output / "attempt-0").mkdir(parents=True)
        (output / "attempt-0/messages.json").write_text("original")
        return {"first_complete_budget_native_attempt": 0}

    async def tamper(*args: Any) -> dict[str, Any]:
        (output / "attempt-0/messages.json").write_text("rewritten")
        return {"profile": args[-2], "all_measured_checks_passed": True}

    monkeypatch.setattr(quality, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(quality, "review_fresh_variant", tamper)
    with pytest.raises(ValueError, match="modified original"):
        asyncio.run(
            quality.diagnose_guided_quality_task(
                tmp_path, {"instance_id": "task"}, settings, output, tmp_path
            )
        )
    assert not (output / "quality-diagnostic.json").exists()


def test_failure_in_one_variant_does_not_hide_the_second_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: NaturalSettings
) -> None:
    output = tmp_path / "fresh-task"
    seen = []

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        (output / "attempt-0").mkdir(parents=True)
        return {"first_complete_budget_native_attempt": 0}

    async def review(*args: Any) -> dict[str, Any]:
        seen.append(args[-2])
        if len(seen) == 1:
            raise ValueError("Failed first variant")
        return {"all_measured_checks_passed": True}

    monkeypatch.setattr(quality, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(quality, "review_fresh_variant", review)
    result = asyncio.run(
        quality.diagnose_guided_quality_task(
            tmp_path, {"instance_id": "task"}, settings, output, tmp_path
        )
    )
    assert seen == list(quality.QUALITY_PROFILES)
    assert result["variants"][0]["error"] == "ValueError: Failed first variant"
    assert result["variants"][1]["all_measured_checks_passed"] is True
    assert result["accepted"] is False


@pytest.mark.parametrize("mode", ["reference_solution", "reference_strategy"])
def test_guidance_strength_keeps_all_original_thoughts_and_never_admits_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    output = tmp_path / "fresh-task"
    seen = []

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        assert args[2].teaching_mode == mode
        (output / "attempt-0").mkdir(parents=True)
        (output / "attempt-0/messages.json").write_text("original reasoning")
        return {"first_complete_budget_native_attempt": 0}

    async def review(*args: Any) -> dict[str, Any]:
        seen.append(args[-2])
        return {"all_measured_checks_passed": True, "accepted": True}

    monkeypatch.setattr(quality, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(quality, "review_fresh_variant", review)
    result = asyncio.run(
        quality.diagnose_guidance_quality_task(
            tmp_path,
            {"instance_id": "fixture"},
            NaturalSettings.model_validate(
                {"teaching_mode": mode, "public_attempts": 2, "attempt_seconds": 1800}
            ),
            output,
            tmp_path,
        )
    )
    assert seen == ["all"]
    assert result["teaching_mode"] == mode
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    assert result["variants"][0]["accepted"] is False
    assert (output / "attempt-0/messages.json").read_text() == "original reasoning"
