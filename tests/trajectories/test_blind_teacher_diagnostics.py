import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories import blind_teacher_diagnostics as subject
from gemma4_agent.trajectories.natural import NaturalSettings


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("budgeted", [False, True])
def test_blind_source_selection_precedes_quality_and_never_repairs_or_promotes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    complete: bool,
    budgeted: bool,
) -> None:
    events = []

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append(("generate", kwargs))
        assert args[2].teaching_mode == "unassisted"
        output = args[3]
        output.mkdir()
        if complete:
            (output / "attempt-1").mkdir()
            (output / "attempt-1/messages.json").write_text("original native messages")
        return {"first_complete_budget_native_attempt": 1} if complete else {}

    async def review(*args: Any) -> dict[str, Any]:
        events.append(("review", args[5].name))
        assert (args[5] / "messages.json").read_text() == "original native messages"
        return {"all_measured_checks_passed": True, "accepted": True, "training_qualified": True}

    monkeypatch.setattr(subject, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(subject, "review_fresh_variant", review)
    settings = NaturalSettings(
        public_attempts=2,
        attempt_seconds=1800,
        completion_control="budgeted_blind_v1" if budgeted else "ordinary",
        response_tokens=4096,
    )
    result = asyncio.run(
        subject.diagnose_blind_teacher_task(
            tmp_path,
            {"instance_id": "dev-1"},
            settings,
            tmp_path / "source",
            tmp_path,
        )
    )
    assert events[0] == (
        "generate",
        {
            "source_method": "budgeted_blind_native_v1" if budgeted else "blind_native_v1",
            "source_completion_limit": 8192,
            "native_preparation": "bounded_native_v1",
        },
    )
    assert [e[0] for e in events] == (["generate", "review"] if complete else ["generate"])
    assert not result["accepted"]
    assert not result["training_qualified"]
    assert not result["variants"][0]["training_qualified"]
    assert not list(tmp_path.rglob("sft.json"))


def test_finished_or_partial_pilot_cannot_be_resumed(tmp_path: Path) -> None:
    (tmp_path / "artifacts").mkdir()
    with pytest.raises(ValueError, match="cannot resume"):
        asyncio.run(subject.run_blind_teacher_quality(tmp_path, tmp_path, tmp_path))


def test_new_environment_profiles_reach_both_source_and_replay_without_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append(("source", kwargs))
        (args[3] / "attempt-0").mkdir(parents=True)
        (args[3] / "attempt-0/messages.json").write_text("original native data")
        return {"first_complete_budget_native_attempt": 0}

    async def review(*args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append(("replay", {"preparation": args[7], **kwargs}))
        return {"all_measured_checks_passed": True, "training_qualified": True}

    monkeypatch.setattr(subject, "diagnose_guided_native_task", generate)
    monkeypatch.setattr(subject, "review_fresh_variant", review)
    result = asyncio.run(
        subject.diagnose_blind_teacher_task(
            tmp_path,
            {"instance_id": "task"},
            NaturalSettings(public_attempts=1, attempt_seconds=1800),
            tmp_path / "new-source",
            tmp_path,
            native_preparation="bounded_native_v2",
            native_extraction="preserve_safe_original_symlinks_v1",
        )
    )
    assert events[0][1]["native_preparation"] == "bounded_native_v2"
    assert events[0][1]["native_extraction"] == "preserve_safe_original_symlinks_v1"
    assert events[1] == (
        "replay",
        {
            "preparation": "bounded_native_v2",
            "native_extraction": "preserve_safe_original_symlinks_v1",
        },
    )
    assert result["native_preparation_profile"] == "bounded_native_v2"
    assert result["native_extraction_profile"] == "preserve_safe_original_symlinks_v1"
    assert not result["training_qualified"]
    assert not result["variants"][0]["training_qualified"]


@pytest.mark.parametrize(
    ("preparation", "extraction"),
    [
        ("legacy", "data_v1"),
        ("unknown", "data_v1"),
        ("bounded_native_v2", "unknown"),
    ],
)
def test_invalid_registered_environment_profiles_refuse_before_endpoint_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preparation: str,
    extraction: str,
) -> None:
    root, output = tmp_path / "cohort", tmp_path / "new-study"
    root.mkdir()
    output.mkdir()
    (root / "manifest.json").write_text("{}")
    (root / "tasks.jsonl").write_text(json.dumps({"instance_id": "task"}) + "\n")
    registration = {
        "scope": "quarantined_blind_native_teacher_pilot_v1",
        "source_method": "blind_native_v1",
        "source_completion_limit": 8192,
        "training_export_authorized": False,
        "no_later_promotion": True,
        "source_hashes": {},
        "parent_manifest_sha256": subject.digest(root / "manifest.json"),
        "workers": 1,
        "ids": ["task"],
        "generation_settings": NaturalSettings(
            public_attempts=1, attempt_seconds=1800
        ).model_dump(),
        "native_preparation_profile": preparation,
        "native_extraction_profile": extraction,
    }
    (output / "registration.json").write_text(json.dumps(registration))
    config = SimpleNamespace(teacher_protocol="deepseek_vllm", teacher_tokenizer="fixture")
    monkeypatch.setattr(subject, "validate_inputs", lambda _: (config, {}))

    async def forbidden(*args: Any) -> dict[str, Any]:
        pytest.fail("Invalid environment registration reached endpoint access")

    monkeypatch.setattr(subject, "inspect_teacher_endpoint", forbidden)
    with pytest.raises(ValueError, match=r"preparation|extraction"):
        asyncio.run(subject.run_blind_teacher_quality(root, output, tmp_path))
