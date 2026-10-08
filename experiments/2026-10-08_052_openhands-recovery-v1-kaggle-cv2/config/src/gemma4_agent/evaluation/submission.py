from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SubmissionSettings:
    budgets: dict[str, int | float]
    sampling: dict[str, Any]


def read_sample_settings(submission: Path) -> SubmissionSettings:
    """Read the supplied sample's explicit values without inventing task limits."""
    configuration = yaml.safe_load((submission / "eval_config.yaml").read_text())
    evaluation = configuration["evaluation"]
    budgets = {}
    for key in ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"):
        value = evaluation[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"Sample budget must be positive: {key}")
        if key != "max_time_minutes" and not isinstance(value, int):
            raise ValueError(f"Sample budget must be integral: {key}")
        budgets[key] = value
    sampling = yaml.safe_load((submission / "configs/sampling.yaml").read_text())
    if not isinstance(sampling, dict):
        raise ValueError("Sample sampling configuration must be a mapping")
    return SubmissionSettings(budgets=budgets, sampling=sampling)
