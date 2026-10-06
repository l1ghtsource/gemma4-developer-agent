import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline.discovery import (
    DiscoveryConfig,
    discover,
    owner_pool,
    rejection_reasons,
    search_page,
)
from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig, Repository


@pytest.fixture
def discovery_config() -> DiscoveryConfig:
    return DiscoveryConfig(pushed_since=date(2024, 10, 6), created_until=date(2026, 10, 6))


@pytest.fixture
def repository_node() -> dict[str, Any]:
    return {
        "id": "repo-1",
        "nameWithOwner": "owner/package",
        "url": "https://github.com/owner/package",
        "description": "Python library",
        "stargazerCount": 250,
        "diskUsage": 100,
        "pushedAt": "2026-10-01T00:00:00Z",
        "createdAt": "2020-01-01T00:00:00Z",
        "isArchived": False,
        "isFork": False,
        "hasIssuesEnabled": True,
        "primaryLanguage": {"name": "Python"},
        "licenseInfo": {"spdxId": "MIT"},
        "issues": {"totalCount": 10},
        "pullRequests": {"totalCount": 10},
    }


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("issues", {"totalCount": 9}, "insufficient_closed_issues"),
        ("pullRequests", {"totalCount": 9}, "insufficient_merged_prs"),
        ("licenseInfo", None, "unsupported_head_license"),
        ("pushedAt", "2024-10-05T23:59:59Z", "stale"),
        ("isFork", True, "fork"),
        ("nameWithOwner", "owner/awesome-python", "resource_catalog"),
    ],
)
def test_repository_filter(
    discovery_config: DiscoveryConfig,
    repository_node: dict[str, Any],
    field: str,
    value: Any,
    reason: str,
) -> None:
    repository_node[field] = value
    assert reason in rejection_reasons(repository_node, discovery_config, set(), ["MIT"])


def test_owner_assignment_preserves_reserved_pools(discovery_config: DiscoveryConfig) -> None:
    assert owner_pool("OWNER", discovery_config, {"owner": "external_blind"}) == "external_blind"
    assert owner_pool("OWNER", discovery_config, {}) == owner_pool("owner", discovery_config, {})


def test_resource_limit_reduces_page_size_without_accepting_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[str] = []

    def query(self: GitHub, args: list[str]) -> dict[str, Any]:
        requests.append(args[-1])
        if "first:100" in args[-1]:
            raise GitHubUnavailable("GraphQL resource limit", kind="resource_limit")
        return {
            "data": {
                "search": {
                    "repositoryCount": 1,
                    "nodes": [],
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                }
            }
        }

    monkeypatch.setattr(GitHub, "query", query)
    page = search_page(GitHub(tmp_path), "language:Python", "existing-cursor")
    assert page["_page_size"] == 50
    assert len(requests) == 2
    assert all('after:"existing-cursor"' in request for request in requests)


def test_discovery_splits_search_cap_and_never_queries_heldout_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repository_node: dict[str, Any]
) -> None:
    config = DiscoveryConfig(
        min_stars=200,
        max_stars=201,
        pushed_since=date(2024, 10, 6),
        created_until=date(2026, 10, 6),
    )
    reservations = PipelineConfig(
        blocked_owners=["blocked"],
        repositories=[
            Repository(repo="owner/package", family="owner", pool="external_blind", domain="test")
        ],
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"counts": {"dev": {"by_repo": {"blocked/package": 1}}}}))
    queries: list[str] = []

    def query(self: GitHub, args: list[str]) -> dict[str, Any]:
        document = args[-1]
        queries.append(document)
        count = 1001 if "stars:200..201" in document else 1
        node = dict(repository_node)
        node["stargazerCount"] = 200 if "stars:200..200" in document else 201
        node["nameWithOwner"] = (
            "owner/package" if node["stargazerCount"] == 200 else "blocked/package"
        )
        node["id"] = node["nameWithOwner"]
        return {
            "data": {
                "search": {
                    "repositoryCount": count,
                    "nodes": [node],
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                }
            }
        }

    monkeypatch.setattr(GitHub, "query", query)
    output = tmp_path / "discovery"
    report = discover(config, reservations, manifest, output)
    assert report["repositories_eligible"] == 1
    assert report["by_pool"] == {"external_blind": 1}
    assert report["search_shards"] == 2
    assert not any("closingIssuesReferences" in query or "body" in query for query in queries)
    frozen = json.loads((output / "pipeline-config.json").read_text())
    assert frozen["repositories"][0]["pool"] == "external_blind"
    # Reopening the run with changed thresholds cannot silently reassign families.
    with pytest.raises(ValueError, match="frozen"):
        discover(
            config.model_copy(update={"min_closed_issues": 11}), reservations, manifest, output
        )
