import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline import build as builder
from gemma4_agent.data_pipeline.discovery import DiscoveryConfig
from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig, sha256, write_json
from gemma4_agent.data_pipeline.quality import Quarantine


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


@pytest.mark.parametrize("returncode", [0, 1])
def test_non_json_server_response_is_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=[],
            returncode=returncode,
            stdout="Bad Gateway",
            stderr="HTTP 500" if returncode else "",
        ),
    )
    monkeypatch.setattr("gemma4_agent.data_pipeline.github.time.sleep", lambda delay: None)
    with pytest.raises(GitHubUnavailable) as error:
        GitHub(tmp_path).query(["graphql", "-f", "query={viewer{login}}"])
    assert error.value.kind == "transient"
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("returncode", [0, 1])
def test_missing_original_issue_quarantines_task_instead_of_stopping_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    response = {
        "data": {"repository": {"issue": None}},
        "errors": [{"type": "NOT_FOUND", "message": "Could not resolve to an Issue"}],
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=[], returncode=returncode, stdout=json.dumps(response), stderr="Issue not found"
        ),
    )
    with pytest.raises(Quarantine, match="linked_reference_not_issue"):
        GitHub(tmp_path).issue("owner/repository", 1)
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


def test_completed_discovery_reused_only_with_identical_verified_inputs(tmp_path: Path) -> None:
    config = DiscoveryConfig(pushed_since=date(2024, 10, 6), created_until=date(2026, 10, 6))
    reservations = PipelineConfig(blocked_owners=[], repositories=[])
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    inputs = tmp_path / "discovery-config.json"
    pipeline = tmp_path / "pipeline-config.json"
    write_json(
        inputs,
        {
            "discovery": config.model_dump(mode="json"),
            "reservations": reservations.model_dump(mode="json"),
            "competition_manifest_sha256": sha256(manifest.read_bytes()),
        },
    )
    write_json(pipeline, reservations.model_dump(mode="json"))
    report = {
        "status": "complete",
        "discovery_config_sha256": sha256(inputs.read_bytes()),
        "pipeline_config_sha256": sha256(pipeline.read_bytes()),
    }
    write_json(tmp_path / "discovery-report.json", report)
    assert builder.load_completed_discovery(config, reservations, manifest, tmp_path) == report
    with pytest.raises(ValueError, match="frozen"):
        builder.load_completed_discovery(
            config.model_copy(update={"min_stars": 201}), reservations, manifest, tmp_path
        )
    pipeline.write_text("{}")
    with pytest.raises(ValueError, match="integrity"):
        builder.load_completed_discovery(config, reservations, manifest, tmp_path)
