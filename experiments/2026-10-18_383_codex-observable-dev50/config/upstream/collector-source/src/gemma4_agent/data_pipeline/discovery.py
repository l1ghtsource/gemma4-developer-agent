import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

from pydantic import Field, model_validator

from gemma4_agent.data_pipeline.collection import assert_no_competition_overlap, freeze
from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import (
    PipelineConfig,
    Pool,
    Repository,
    StrictModel,
    sha256,
    write_json,
)


class DiscoveryConfig(StrictModel):
    version: str = "github_discovery_v1"
    min_stars: int = Field(default=200, ge=0)
    max_stars: int = Field(default=1000000, ge=0)
    pushed_since: date
    created_until: date
    min_closed_issues: int = Field(default=10, ge=1)
    min_merged_prs: int = Field(default=10, ge=1)
    max_size_kib: int = Field(default=500000, ge=1)
    selection_percent: int = Field(default=10, ge=0, le=100)
    blind_percent: int = Field(default=10, ge=0, le=100)
    split_salt: str = "github-owner-pools-v1"

    @model_validator(mode="after")
    def valid_ranges(self) -> "DiscoveryConfig":
        if self.min_stars > self.max_stars or self.selection_percent + self.blind_percent > 100:
            raise ValueError("Invalid discovery ranges")
        if self.pushed_since > self.created_until or self.created_until < date(2008, 1, 1):
            raise ValueError("Invalid discovery dates")
        return self


def owner_pool(owner: str, config: DiscoveryConfig, reserved: dict[str, Pool]) -> Pool:
    owner = owner.lower()
    if owner in reserved:
        return reserved[owner]
    bucket = int(sha256(config.split_salt + ":" + owner)[:16], 16) % 100
    if bucket < config.blind_percent:
        return "external_blind"
    if bucket < config.blind_percent + config.selection_percent:
        return "external_selection"
    return "external_dev"


def rejection_reasons(
    node: dict[str, Any], config: DiscoveryConfig, blocked: set[str], licenses: list[str]
) -> list[str]:
    topics = [row["topic"]["name"] for row in node.get("repositoryTopics", {}).get("nodes", [])]
    owner, name = node["nameWithOwner"].lower().split("/")
    checks = {
        "competition_owner": owner in blocked,
        "fork": node["isFork"],
        "archived": node["isArchived"],
        "issues_disabled": not node["hasIssuesEnabled"],
        "not_primary_python": (node["primaryLanguage"] or {}).get("name") != "Python",
        "stars_outside_range": not config.min_stars <= node["stargazerCount"] <= config.max_stars,
        "stale": not node["pushedAt"] or node["pushedAt"][:10] < config.pushed_since.isoformat(),
        "insufficient_closed_issues": node["issues"]["totalCount"] < config.min_closed_issues,
        "insufficient_merged_prs": node["pullRequests"]["totalCount"] < config.min_merged_prs,
        "unsupported_head_license": (node["licenseInfo"] or {}).get("spdxId") not in licenses,
        "repository_size_limit": node["diskUsage"] > config.max_size_kib,
        "resource_catalog": name.startswith("awesome")
        or bool(set(topics) & {"awesome-list", "awesome-lists", "cheatsheet", "cheatsheets"}),
    }
    return [key for key, failed in checks.items() if failed]


def search_page(
    api: GitHub, query: str, cursor: str | None, *, count_only: bool = False, size: int = 100
) -> dict[str, Any]:
    after = ",after:" + json.dumps(cursor) if cursor else ""
    fields = (
        "nodes { ... on Repository { id nameWithOwner url description "
        "stargazerCount pushedAt createdAt isArchived isFork hasIssuesEnabled diskUsage "
        "primaryLanguage { name } licenseInfo { spdxId } issues(states:CLOSED) { totalCount } "
        "pullRequests(states:MERGED) { totalCount } } } pageInfo { hasNextPage endCursor }"
    )
    document = (
        f"query {{ search(query:{json.dumps(query)},type:REPOSITORY,"
        f"first:{1 if count_only else size}{after}) {{ repositoryCount "
        + ("" if count_only else fields)
        + " } rateLimit { remaining resetAt cost } }"
    )
    try:
        page = api.query(["graphql", "-f", "query=" + document])["data"]["search"]
    except GitHubUnavailable as error:
        if error.kind != "resource_limit" or count_only or size <= 1:
            raise
        return search_page(api, query, cursor, size=max(1, size // 2))
    return {**page, "_page_size": size}


def discover(
    config: DiscoveryConfig, reservations: PipelineConfig, manifest: Path, root: Path
) -> dict[str, Any]:
    assert_no_competition_overlap(reservations, manifest)
    payload = {
        "discovery": config.model_dump(mode="json"),
        "reservations": reservations.model_dump(mode="json"),
        "competition_manifest_sha256": sha256(manifest.read_bytes()),
    }
    checkpoint = root / "discovery-config.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()) != payload:
        raise ValueError("Discovery inputs are frozen; use a new output directory")
    write_json(checkpoint, payload)
    counts = json.loads(manifest.read_text())["counts"]
    blocked = {name.lower() for name in reservations.blocked_owners}
    blocked.update(
        repo.split("/")[0].lower() for pool in counts.values() for repo in pool["by_repo"]
    )
    reserved = {repo.repo.split("/")[0].lower(): repo.pool for repo in reservations.repositories}
    profiles = {repo.repo.lower(): repo for repo in reservations.repositories}
    api = GitHub(root / "github-cache")
    seen: dict[str, dict[str, Any]] = {}
    shards = []
    planned: list[tuple[str, int]] = []
    lock = Lock()
    failures: list[Exception] = []

    def visit(low: int, high: int, start: date, end: date) -> None:
        query = (
            f"language:Python stars:{low}..{high} pushed:>={config.pushed_since} "
            f"created:{start}..{end} archived:false fork:false sort:stars-desc"
        )
        page = search_page(api, query, None, count_only=True)
        count = page["repositoryCount"]
        if count > 1000:
            if low < high:
                middle = (low + high) // 2
                visit(low, middle, start, end)
                visit(middle + 1, high, start, end)
            elif start < end:
                middle_date = start + (end - start) // 2
                visit(low, high, start, middle_date)
                visit(low, high, middle_date + timedelta(days=1), end)
            else:
                raise RuntimeError("Unpartitionable search shard; coverage would be truncated")
            return
        planned.append((query, count))

    def read_shard(item: tuple[str, int]) -> None:
        if failures:
            raise failures[0]
        query, count = item
        page = search_page(api, query, None)
        cursors: set[str] = set()
        page_count, fetched = 0, 0
        while True:
            if failures:
                raise failures[0]
            page_count += 1
            for node in page["nodes"]:
                if node is None:
                    raise RuntimeError("Search returned an inaccessible repository")
                fetched += 1
                name = node["nameWithOwner"].lower()
                reasons = rejection_reasons(node, config, blocked, reservations.allowed_licenses)
                record = {
                    "metadata": node,
                    "reasons": reasons,
                    "pool": owner_pool(name.split("/")[0], config, reserved),
                    "family": name.split("/")[0],
                    "environment_profile": "pilot_pinned" if name in profiles else "pending",
                    "training_eligible": False,
                    "benchmark_overlap_audit": "pending",
                }
                with lock:
                    if name in seen and seen[name]["metadata"]["id"] != node["id"]:
                        raise ValueError("Repository identity changed during discovery")
                    seen[name] = record
                    write_json(root / "repositories" / (name.replace("/", "__") + ".json"), record)
            if not page["pageInfo"]["hasNextPage"]:
                break
            cursor = page["pageInfo"]["endCursor"]
            if not cursor or cursor in cursors or page_count >= 1000:
                raise RuntimeError("Incomplete search pagination; split or restart discovery")
            cursors.add(cursor)
            page = search_page(api, query, cursor, size=page["_page_size"])
        with lock:
            shards.append({"query": query, "reported_count": count, "fetched": fetched})
            write_json(root / "search-shards.json", sorted(shards, key=lambda row: row["query"]))
            print(
                json.dumps({"stage": "discovery", "seen": len(seen), "shards": len(shards)}),
                flush=True,
            )

    def fetch_shard(item: tuple[str, int]) -> None:
        try:
            read_shard(item)
        except Exception as error:
            with lock:
                if not failures:
                    failures.append(error)
            raise

    # Smaller initial ranges avoid repeatedly querying a very broad high-star range.
    low = config.min_stars
    while low <= config.max_stars:
        high = min(config.max_stars, max(low + 1, low * 2 - 1))
        visit(low, high, date(2008, 1, 1), config.created_until)
        low = high + 1
    write_json(
        root / "search-plan.json", [{"query": query, "count": count} for query, count in planned]
    )
    with ThreadPoolExecutor(max_workers=4) as workers:
        for _result in workers.map(fetch_shard, planned):
            pass
    accepted = [row for row in seen.values() if not row["reasons"]]
    repositories = []
    for row in sorted(accepted, key=lambda row: row["metadata"]["nameWithOwner"].lower()):
        name = row["metadata"]["nameWithOwner"]
        profile = profiles.get(name.lower())
        repositories.append(
            profile
            if profile is not None
            else Repository(
                repo=name, family=row["family"], pool=row["pool"], domain="unclassified"
            )
        )
    pipeline = reservations.model_copy(update={"repositories": repositories})
    # Validate every automatically assigned family before any task content is fetched.
    pipeline = PipelineConfig.model_validate(pipeline.model_dump())
    assert_no_competition_overlap(pipeline, manifest)
    freeze(pipeline, root / "tasks")
    write_json(root / "pipeline-config.json", pipeline.model_dump(mode="json"))
    result = {
        "status": "complete",
        "repositories_seen": len(seen),
        "repositories_eligible": len(accepted),
        "repositories_rejected": len(seen) - len(accepted),
        "by_pool": dict(Counter(row["pool"] for row in accepted)),
        "by_license": dict(Counter(row["metadata"]["licenseInfo"]["spdxId"] for row in accepted)),
        "reasons": dict(Counter(reason for row in seen.values() for reason in row["reasons"])),
        "search_shards": len(shards),
        "count_mismatch_shards": sum(row["reported_count"] != row["fetched"] for row in shards),
        "discovery_config_sha256": sha256(checkpoint.read_bytes()),
        "pipeline_config_sha256": sha256((root / "pipeline-config.json").read_bytes()),
        "coverage": "Dated API-visible search; mutable GitHub index, not all GitHub repositories",
        "training_eligible": False,
    }
    write_json(root / "discovery-report.json", result)
    return result
