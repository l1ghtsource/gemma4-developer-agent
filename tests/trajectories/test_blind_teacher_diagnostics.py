import asyncio
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories import blind_teacher_diagnostics as subject
from gemma4_agent.trajectories.natural import NaturalSettings


@pytest.mark.parametrize("complete", [False, True])
def test_blind_source_selection_precedes_quality_and_never_repairs_or_promotes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    complete: bool,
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
    settings = NaturalSettings(public_attempts=2, attempt_seconds=1800)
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
            "source_method": "blind_native_v1",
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
