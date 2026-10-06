import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline import build as builder
from gemma4_agent.data_pipeline.discovery import DiscoveryConfig
from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig


def test_partial_graphql_response_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=json.dumps(
                {"data": {"partial": True}, "errors": [{"message": "resource limit"}]}
            ),
            stderr="",
        ),
    )
    with pytest.raises(GitHubUnavailable, match="partial"):
        GitHub(tmp_path).query(["graphql", "-f", "query={viewer{login}}"])
    assert not list(tmp_path.glob("*.json"))


def test_rate_limit_retries_preserve_progress_without_quarantining_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actions: list[str] = []

    def action() -> dict[str, int]:
        actions.append("read")
        if len(actions) == 1:
            raise GitHubUnavailable("GitHub rate limit; resume after reset")
        return {"normalized": 3}

    monkeypatch.setattr(builder, "rate_limit_delay", lambda: 0)
    assert builder.retry_rate_limit(action, tmp_path, "normalization") == {"normalized": 3}
    assert len(actions) == 2
    assert not (tmp_path / "status").exists()


def test_build_keeps_total_budget_across_rate_limit_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = PipelineConfig(blocked_owners=[], repositories=[])
    monkeypatch.setattr(builder, "discover", lambda *args: {"repositories_eligible": 10})
    monkeypatch.setattr(builder, "load_config", lambda path: pipeline)
    monkeypatch.setattr(builder, "build_queue", lambda *args, **kwargs: {"status": "complete"})
    listed = 0
    budgets: list[int] = []

    def report(root: Path) -> dict[str, int]:
        return {"listed": listed}

    def collect(config: PipelineConfig, root: Path, **kwargs: Any) -> dict[str, int]:
        nonlocal listed
        budgets.append(kwargs["max_tasks"])
        if len(budgets) == 1:
            listed += 3
            raise GitHubUnavailable("GitHub rate limit")
        listed += kwargs["max_tasks"]
        return report(root)

    monkeypatch.setattr(builder, "collection_report", report)
    monkeypatch.setattr(builder, "collect", collect)
    monkeypatch.setattr(builder, "rate_limit_delay", lambda: 0)
    result = builder.build(
        DiscoveryConfig(pushed_since=date(2024, 10, 6), created_until=date(2026, 10, 6)),
        pipeline,
        tmp_path / "manifest.json",
        tmp_path,
        since=date(2023, 10, 6),
        until=date(2026, 10, 6),
        pr_limit=100,
        max_tasks=5,
    )
    assert budgets == [5, 2]
    assert result["collection"]["listed"] == 5
    assert result["training_eligible"] is False
    assert result["execution_verification"] == "separate_Linux_worker_required"
