from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline.github import GitHub
from gemma4_agent.data_pipeline.hydration import TaskGitHub
from gemma4_agent.data_pipeline.quality import Quarantine, historical_problem


@pytest.fixture
def context(tmp_path: Path) -> TaskGitHub:
    issue: dict[str, Any] = {
        "number": 3,
        "repository": {"nameWithOwner": "owner/repo"},
        "title": "Solution disclosed",
        "body": "Original bug report",
        "createdAt": "2024-01-01T00:00:00Z",
        "lastEditedAt": None,
        "url": "https://github.com/owner/repo/issues/3",
        "timelineItems": {
            "nodes": [
                {
                    "createdAt": "2024-03-01T00:00:00Z",
                    "previousTitle": "Bug",
                    "currentTitle": "Solution disclosed",
                }
            ],
            "pageInfo": {"hasNextPage": False},
        },
    }
    pr = {
        "merged": True,
        "author": {"__typename": "User"},
        "changedFiles": 2,
        "body": "Fixes #3",
        "mergeCommit": {"oid": "a" * 40},
        "url": "https://github.com/owner/repo/pull/4",
        "createdAt": "2024-01-02T00:00:00Z",
        "baseRefOid": "b" * 40,
        "files": {
            "nodes": [{"path": "module.py"}, {"path": "tests/test_module.py"}],
            "pageInfo": {"hasNextPage": False},
        },
        "commits": {
            "nodes": [
                {
                    "commit": {
                        "oid": "a" * 40,
                        "authoredDate": "2024-02-01T00:00:00Z",
                        "committedDate": "2024-02-01T00:00:00Z",
                    }
                }
            ],
            "pageInfo": {"hasNextPage": False},
        },
        "closingIssuesReferences": {"nodes": [issue], "pageInfo": {"hasNextPage": False}},
    }
    return TaskGitHub(
        GitHub(tmp_path),
        "owner/repo",
        4,
        {"isFork": False, "licenseInfo": {"spdxId": "MIT"}, "pullRequest": pr},
    )


def test_hydration_preserves_source_fields_and_historical_title(context: TaskGitHub) -> None:
    assert context.metadata()["license"]["spdx_id"] == "MIT"
    pr = context.query(["repos/owner/repo/pulls/4"])
    assert pr["merge_commit_sha"] == "a" * 40
    assert pr["base"]["sha"] == "b" * 40
    assert context.pages("repos/owner/repo/pulls/4/files") == [
        {"filename": "module.py"},
        {"filename": "tests/test_module.py"},
    ]
    commits = context.pages("repos/owner/repo/pulls/4/commits")
    assert commits[0]["commit"]["author"]["date"] == "2024-02-01T00:00:00Z"
    assert context.linked_issues("owner/repo", 4) == [3]
    issue = context.issue("owner/repo", 3)
    assert historical_problem([issue], "2024-02-01T00:00:00Z", 10) == "Bug\n\nOriginal bug report"
    assert "timelineItems" in context.pr["closingIssuesReferences"]["nodes"][0]


def test_hydration_falls_back_for_incomplete_connections(
    context: TaskGitHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    context.pr["files"]["pageInfo"]["hasNextPage"] = True
    monkeypatch.setattr(
        context.api, "pages", lambda endpoint: [{"filename": "from_full_pagination"}]
    )
    assert context.pages("repos/owner/repo/pulls/4/files")[0]["filename"] == "from_full_pagination"
    context.pr["closingIssuesReferences"]["nodes"][0]["timelineItems"]["pageInfo"][
        "hasNextPage"
    ] = True
    monkeypatch.setattr(context.api, "issue", lambda repo, number: {"renames": ["full_history"]})
    assert context.issue("owner/repo", 3)["renames"] == ["full_history"]


def test_hydration_rejects_cross_repo_issue(context: TaskGitHub) -> None:
    context.pr["closingIssuesReferences"]["nodes"][0]["repository"]["nameWithOwner"] = "other/repo"
    with pytest.raises(Quarantine, match="cross_repo_issue"):
        context.linked_issues("owner/repo", 4)
