import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.collection import freeze
from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig, Repository, sha256, write_json
from gemma4_agent.data_pipeline.quality import is_test, issue_links


def pull_page(api: GitHub, repo: str, cursor: str | None, *, size: int = 50) -> dict[str, Any]:
    owner, name = repo.split("/")
    after = ",after:" + json.dumps(cursor) if cursor else ""
    query = (
        f"query {{ repository(owner:{json.dumps(owner)},name:{json.dumps(name)}) {{ "
        f"pullRequests(states:MERGED,first:{size},orderBy:{{field:UPDATED_AT,direction:DESC}}{after}) {{ "
        "nodes { number title body mergedAt updatedAt isDraft changedFiles "
        "author { __typename } closingIssuesReferences { totalCount } "
        "files(first:20) { nodes { path } totalCount } } pageInfo { endCursor hasNextPage } } } "
        "rateLimit { remaining resetAt cost } }"
    )
    try:
        repository = api.query(["graphql", "-f", "query=" + query])["data"]["repository"]
    except GitHubUnavailable as error:
        if error.kind not in {"resource_limit", "transient"} or size <= 1:
            raise
        return pull_page(api, repo, cursor, size=max(1, size // 2))
    if repository is None:
        raise RuntimeError("Repository unavailable during PR indexing")
    return {**repository["pullRequests"], "_page_size": size}


def prefilter(row: dict[str, Any], repo: str, config: PipelineConfig) -> list[str]:
    files = row.get("files")
    if (
        not isinstance(files, dict)
        or not isinstance(files.get("nodes"), list)
        or any(
            not isinstance(node, dict) or not isinstance(node.get("path"), str)
            for node in files["nodes"]
        )
    ):
        return ["unavailable_pr_files"]
    reasons = []
    if row["isDraft"] or (row["author"] or {}).get("__typename") == "Bot":
        reasons.append("draft_or_bot")
    if re.search(r"(?i)\b(refactor|revert|bump|pre-commit|formatting|release)\b", row["title"]):
        reasons.append("mechanical_or_release_title")
    if not 2 <= row["changedFiles"] <= config.max_files:
        reasons.append("changed_files_limit")
    if row["files"]["totalCount"] != row["changedFiles"]:
        reasons.append("inconsistent_file_count")
    paths = [node["path"] for node in row["files"]["nodes"]]
    if not any(is_test(path) for path in paths):
        reasons.append("no_python_test_change")
    if not any(path.endswith(".py") and not is_test(path) for path in paths):
        reasons.append("no_production_python_change")
    if not row["closingIssuesReferences"]["totalCount"] and not issue_links(
        row["body"] or "", repo
    ):
        reasons.append("missing_original_issue_link")
    return reasons


def index_repository(
    api: GitHub,
    repository: Repository,
    config: PipelineConfig,
    since: date,
    until: date,
    limit: int,
) -> dict[str, Any]:
    rows, rejects = [], Counter()
    cursor: str | None = None
    cursors: set[str] = set()
    seen: set[int] = set()
    complete = False
    pages = 0
    size = 50
    while len(seen) < limit:
        page = pull_page(api, repository.repo, cursor, size=size)
        size = page["_page_size"]
        pages += 1
        reached_since = False
        for row in page["nodes"]:
            if len(seen) >= limit:
                break
            if row["number"] in seen:
                continue
            if row["updatedAt"][:10] < since.isoformat():
                reached_since = True
                break
            seen.add(row["number"])
            if (
                not row["mergedAt"]
                or not since.isoformat() <= row["mergedAt"][:10] <= until.isoformat()
            ):
                rejects["outside_merge_window"] += 1
                continue
            reasons = prefilter(row, repository.repo, config)
            if reasons:
                rejects.update(reasons)
                continue
            rows.append(
                {
                    "number": row["number"],
                    "title": row["title"],
                    "merged_at": row["mergedAt"],
                    "changed_files": [node["path"] for node in row["files"]["nodes"]],
                    "source": "github_graphql_prefilter_v1",
                }
            )
        if reached_since or not page["pageInfo"]["hasNextPage"]:
            complete = True
            break
        cursor = page["pageInfo"]["endCursor"]
        if not cursor or cursor in cursors or pages > 100:
            raise RuntimeError("PR pagination did not advance")
        cursors.add(cursor)
    return {
        "repo": repository.repo,
        "pool": repository.pool,
        "listed": len(seen),
        "prefiltered": len(rows),
        "reasons": dict(rejects),
        "rows": rows,
        "window_exhausted": complete,
        "ordering": "updated_desc",
        "training_eligible": False,
    }


def queue_report(root: Path) -> dict[str, Any]:
    rows = [json.loads(path.read_text()) for path in sorted((root / "pr-index").glob("*.json"))]
    config = PipelineConfig.model_validate_json((root / "config.json").read_text())
    planned = sum(repo.pool == "external_dev" for repo in config.repositories)
    report = {
        "status": "complete" if len(rows) == planned else "running",
        "repositories_planned": planned,
        "repositories_indexed": len(rows),
        "prs_listed": sum(row["listed"] for row in rows),
        "prs_prefiltered": sum(row["prefiltered"] for row in rows),
        "reasons": dict(sum((Counter(row["reasons"]) for row in rows), Counter())),
        "fully_scanned_windows": sum(row["window_exhausted"] for row in rows),
        "heldout_task_content_accessed": False,
        "training_eligible": False,
        "queue_config_sha256": sha256((root / "queue-config.json").read_bytes()),
    }
    write_json(root / "queue-report.json", report)
    return report


def build_queue(
    config: PipelineConfig,
    root: Path,
    *,
    since: date,
    until: date,
    pr_limit: int,
    repo_limit: int = 0,
) -> dict[str, Any]:
    if pr_limit < 1 or repo_limit < 0 or since > until or config.max_files > 20:
        raise ValueError("Invalid PR indexing budget/window or file-page size")
    config_hash = freeze(config, root)
    parameters = {
        "version": "github_pr_queue_v1",
        "since": since.isoformat(),
        "until": until.isoformat(),
        "pr_limit_per_repo": pr_limit,
        "pipeline_config_sha256": config_hash,
    }
    checkpoint = root / "queue-config.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()) != parameters:
        raise ValueError("Queue configuration is frozen; use a new output directory")
    write_json(checkpoint, parameters)
    api = GitHub(root / "github-cache")
    done = 0
    # Hash order avoids spending the entire budget on only the most popular repositories.
    for repository in sorted(config.repositories, key=lambda repo: sha256(repo.repo.lower())):
        if repository.pool != "external_dev":
            continue
        path = root / "pr-index" / (repository.repo.replace("/", "__") + ".json")
        if path.exists():
            continue
        if repo_limit and done >= repo_limit:
            break
        result = index_repository(api, repository, config, since, until, pr_limit)
        write_json(path, result)
        done += 1
        print(
            json.dumps(
                {
                    "stage": "pr_index",
                    "repo": repository.repo,
                    "new_repositories": done,
                    "listed": result["listed"],
                    "prefiltered": result["prefiltered"],
                }
            ),
            flush=True,
        )
        if done == 1 or done % 25 == 0:
            queue_report(root)
    return queue_report(root)
