from pathlib import Path

import yaml

from gemma4_agent.traces.harness import BOUNDED, UNBOUNDED, Phase1Result, write_submission


def make_package(root: Path) -> Path:
    package = root / "package"
    (package / "configs").mkdir(parents=True)
    (package / "prompts").mkdir()
    (package / "agent.yaml").write_text("name: swe_agent\n")
    (package / "prompts/system.md").write_text("Fix the issue.\n")
    (package / "eval_config.yaml").write_text("evaluation:\n  max_time_minutes: 6.0\n")
    (package / "configs/sampling.yaml").write_text(
        "temperature: 0.2\ntop_p: 0.95\nmax_output_tokens: 8192\n"
    )
    return package


def test_profiles_match_the_spec() -> None:
    assert (BOUNDED.max_time_minutes, BOUNDED.max_tool_calls, BOUNDED.max_turns) == (6.0, 40, 60)
    assert (BOUNDED.timeout_seconds, BOUNDED.temperature) == (60, 0.2)
    assert (UNBOUNDED.max_time_minutes, UNBOUNDED.max_tool_calls, UNBOUNDED.max_turns) == (
        30.0,
        150,
        200,
    )
    assert (UNBOUNDED.timeout_seconds, UNBOUNDED.temperature) == (300, 0.6)


def test_write_submission_changes_only_budget_and_temperature(tmp_path: Path) -> None:
    source = make_package(tmp_path)
    target = tmp_path / "unbounded"
    write_submission(source, target, UNBOUNDED)
    assert yaml.safe_load((target / "eval_config.yaml").read_text()) == {
        "evaluation": {
            "max_time_minutes": 30.0,
            "max_tool_calls": 150,
            "max_turns": 200,
            "timeout_seconds": 300,
        }
    }
    sampling = yaml.safe_load((target / "configs/sampling.yaml").read_text())
    assert sampling == {"temperature": 0.6, "top_p": 0.95, "max_output_tokens": 8192}
    assert (target / "prompts/system.md").read_text() == "Fix the issue.\n"
    assert "temperature: 0.2" in (source / "configs/sampling.yaml").read_text()


def test_command_seconds_excludes_model_time() -> None:
    result = Phase1Result("", None, 3, 4, 100.0, 70.0, True, ((1, 1),), ())
    assert result.command_seconds == 30.0
