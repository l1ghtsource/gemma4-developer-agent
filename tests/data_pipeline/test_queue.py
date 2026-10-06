import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig, Pool, Repository
from gemma4_agent.data_pipeline.queue import build_queue, index_repository, prefilter, pull_page


@pytest.fixture
def pull_node() -> dict[str, Any]:
    return {
        "number": 1,
        "title": "Fix incorrect output",
        "body": "Fixes #10",
        "mergedAt": "2026-01-01T00:00:00Z",
        "updatedAt": "2026-01-02T00:00:00Z",
        "isDraft": False,
        "changedFiles": 2,
        "author": {"__typename": "User"},
        "closingIssuesReferences": {"totalCount": 1},
        "files": {"totalCount": 2, "nodes": [{"path": "package.py"}, {"path": "tests/test_x.py"}]},
    }


def test_pr_prefilter_requires_code_test_and_issue(pull_node: dict[str, Any]) -> None:
    config = PipelineConfig(blocked_owners=[], repositories=[])
    assert prefilter(pull_node, "owner/package", config) == []
    pull_node["files"]["nodes"] = [{"path": "package.py"}, {"path": "README.md"}]
    pull_node["body"] = "Documentation only"
    pull_node["closingIssuesReferences"]["totalCount"] = 0
    assert set(prefilter(pull_node, "owner/package", config)) == {
        "no_python_test_change",
        "missing_original_issue_link",
    }


@pytest.mark.parametrize("files", [None, {"nodes": None}, {"nodes": [None]}])
def test_unavailable_pr_files_are_rejected_without_stopping_repository(
    pull_node: dict[str, Any], files: Any
) -> None:
    pull_node["files"] = files
    assert prefilter(
        pull_node, "owner/package", PipelineConfig(blocked_owners=[], repositories=[])
    ) == ["unavailable_pr_files"]


def test_transient_large_page_failure_retries_same_cursor_with_smaller_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pull_node: dict[str, Any]
) -> None:
    requests: list[str] = []

    def query(self: GitHub, args: list[str]) -> dict[str, Any]:
        requests.append(args[-1])
        if "first:50" in args[-1]:
            raise GitHubUnavailable("GitHub server failure", kind="transient")
        return {
            "data": {
                "repository": {
                    "pullRequests": {
                        "nodes": [pull_node],
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                    }
                }
            }
        }

    monkeypatch.setattr(GitHub, "query", query)
    result = pull_page(GitHub(tmp_path), "owner/package", "cursor-50")
    assert result["_page_size"] == 25
    assert len(requests) == 2
    assert all('after:"cursor-50"' in request for request in requests)


def test_late_merge_is_not_missed_using_updated_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pull_node: dict[str, Any]
) -> None:
    repository = Repository(repo="owner/package", family="owner", pool="external_dev", domain="x")
    config = PipelineConfig(blocked_owners=[], repositories=[repository])
    old_merge = {**pull_node, "number": 2, "mergedAt": "2020-01-01T00:00:00Z"}
    requests = []

    def query(self: GitHub, args: list[str]) -> dict[str, Any]:
        requests.append(args)
        page = {
            "nodes": [old_merge] if len(requests) == 1 else [pull_node],
            "pageInfo": {"hasNextPage": len(requests) == 1, "endCursor": "page-2"},
        }
        return {"data": {"repository": {"pullRequests": page}}}

    monkeypatch.setattr(GitHub, "query", query)
    result = index_repository(
        GitHub(tmp_path), repository, config, date(2023, 1, 1), date(2026, 10, 6), 100
    )
    assert [row["number"] for row in result["rows"]] == [1]
    assert len(requests) == 2


def test_queue_resumes_without_reading_heldout_task_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pull_node: dict[str, Any]
) -> None:
    assignments: list[tuple[str, Pool]] = [("dev", "external_dev"), ("blind", "external_blind")]
    repositories = [
        Repository(repo=f"{owner}/package", family=owner, pool=pool, domain="x")
        for owner, pool in assignments
    ]
    config = PipelineConfig(blocked_owners=[], repositories=repositories)
    requests = []

    def query(self: GitHub, args: list[str]) -> dict[str, Any]:
        requests.append(args[-1])
        assert 'owner:"dev"' in args[-1]
        return {
            "data": {
                "repository": {
                    "pullRequests": {
                        "nodes": [pull_node],
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                    }
                }
            }
        }

    monkeypatch.setattr(GitHub, "query", query)
    since, until = date(2023, 1, 1), date(2026, 10, 6)
    report = build_queue(config, tmp_path, since=since, until=until, pr_limit=100)
    assert report["prs_prefiltered"] == 1
    assert report["status"] == "complete"
    assert build_queue(config, tmp_path, since=since, until=until, pr_limit=100) == report
    assert len(requests) == 1
    with pytest.raises(ValueError, match="frozen"):
        build_queue(config, tmp_path, since=since, until=until, pr_limit=200)
    assert (
        json.loads((tmp_path / "pr-index/dev__package.json").read_text())["training_eligible"]
        is False
    )
