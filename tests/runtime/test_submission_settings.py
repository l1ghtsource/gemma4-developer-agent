from pathlib import Path

import pytest

from gemma4_agent.evaluation.submission import read_sample_settings


@pytest.fixture
def submission(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "eval_config.yaml").write_text(
        "evaluation:\n  timeout_seconds: 60\n  max_tool_calls: 10\n"
        "  max_time_minutes: 1\n  max_turns: 50\n"
    )
    (tmp_path / "configs/sampling.yaml").write_text(
        "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 16384\n"
        "thinking_config:\n  thinking_budget: 4096\n  include_thoughts: true\n"
    )
    return tmp_path


def test_limits_come_from_submission_without_mutation_or_seed_injection(submission: Path) -> None:
    before = {p: p.read_bytes() for p in submission.rglob("*.yaml")}
    settings = read_sample_settings(submission)
    assert settings.budgets == {
        "timeout_seconds": 60,
        "max_tool_calls": 10,
        "max_time_minutes": 1,
        "max_turns": 50,
    }
    assert "seed" not in settings.sampling
    assert {p: p.read_bytes() for p in before} == before
    path = submission / "eval_config.yaml"
    path.write_text(path.read_text().replace("max_tool_calls: 10", "max_tool_calls: 11"))
    assert read_sample_settings(submission).budgets["max_tool_calls"] == 11


def test_missing_limits_do_not_receive_assumed_defaults(submission: Path) -> None:
    path = submission / "eval_config.yaml"
    path.write_text(path.read_text().replace("  max_turns: 50\n", ""))
    with pytest.raises(KeyError):
        read_sample_settings(submission)


@pytest.mark.parametrize("value", ["0", "true", "1.5"])
def test_invalid_integral_limits_are_rejected(submission: Path, value: str) -> None:
    path = submission / "eval_config.yaml"
    path.write_text(path.read_text().replace("max_turns: 50", f"max_turns: {value}"))
    with pytest.raises(ValueError, match="budget"):
        read_sample_settings(submission)
