import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.activity import activity
from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Repository,
    sha256,
    write_json,
)
from gemma4_agent.data_pipeline.quality import (
    Quarantine,
    historical_problem,
    is_test,
    issue_links,
    path_role,
    split_patch,
)
from gemma4_agent.data_pipeline.snapshot import build_snapshot, fetch_fix, git, resolve_base


def freeze(config: PipelineConfig, root: Path) -> str:
    payload = config.model_dump(mode="json")
    path = root / "config.json"
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("Configuration is frozen; use a different output directory")
    write_json(path, payload)
    return sha256(path.read_bytes())


def assert_no_competition_overlap(config: PipelineConfig, manifest: Path) -> None:
    counts = json.loads(manifest.read_text())["counts"]
    blocked = {repo.split("/")[0].lower() for pool in counts.values() for repo in pool["by_repo"]}
    for repository in config.repositories:
        if repository.repo.split("/")[0].lower() in blocked:
            raise ValueError(f"Competition family overlap: {repository.repo}")


def normalize(
    api: GitHub,
    repository: Repository,
    summary: dict[str, Any],
    metadata: dict[str, Any],
    config: PipelineConfig,
    root: Path,
) -> Candidate:
    repo, number = repository.repo, summary["number"]
    task_id = f"{repo.replace('/', '__')}-{number}"
    directory = root / "candidates" / task_id
    directory.mkdir(parents=True, exist_ok=True)
    if re.search(r"(?i)\b(refactor|revert|bump|pre-commit|formatting|release)\b", summary["title"]):
        raise Quarantine("mechanical_or_release_title")
    if metadata.get("fork"):
        raise Quarantine("fork_requires_family_review")
    license_spdx = (metadata.get("license") or {}).get("spdx_id")
    if license_spdx not in config.allowed_licenses:
        raise Quarantine("unsupported_or_missing_license")
    pr = api.query([f"repos/{repo}/pulls/{number}"])
    if not pr.get("merged") or pr["user"]["type"] == "Bot":
        raise Quarantine("not_merged_or_bot")
    files = api.pages(f"repos/{repo}/pulls/{number}/files")
    if len(files) != pr["changed_files"]:
        raise Quarantine("incomplete_file_list")
    if not any(is_test(f["filename"]) for f in files):
        raise Quarantine("no_python_test_change")
    for file in files:
        path_role(file["filename"])
    numbers = sorted(
        set(api.linked_issues(repo, number)) | set(issue_links(pr["body"] or "", repo))
    )
    if not numbers or len(numbers) > 3:
        raise Quarantine("missing_or_ambiguous_original_issue")
    commits = api.pages(f"repos/{repo}/pulls/{number}/commits")
    if not commits:
        raise Quarantine("missing_pr_commits")
    cutoff = min(
        commit["commit"][role]["date"] for commit in commits for role in ("author", "committer")
    )
    issues = [api.issue(repo, issue) for issue in numbers]
    problem = historical_problem(issues, cutoff, config.min_problem_chars)
    fix = pr["merge_commit_sha"]
    with activity.phase("git_wait"), activity.downloads, activity.phase("git_fetch"):
        cache = fetch_fix(root / "git", repo, fix)
    base = resolve_base(cache, fix, [commit["sha"] for commit in commits])
    diff = git(cache, "diff", "--no-ext-diff", "--binary", base, fix)
    paths = git(cache, "diff", "--name-only", base, fix).splitlines()
    if set(paths) != {file["filename"] for file in files}:
        raise Quarantine("merge_delta_differs_from_pr")
    parts = split_patch(diff, max_files=config.max_files, max_lines=config.max_changed_lines)
    (directory / "patch.diff").write_text(parts.production)
    (directory / "test_patch.diff").write_text(parts.tests)
    with activity.phase("archive_wait"):
        activity.archives.acquire()
    try:
        with activity.phase("snapshot"):
            snapshot_hash, license_hash = build_snapshot(cache, base, directory / "snapshot.tgz")
    finally:
        activity.archives.release()
    license_files = [
        p
        for p in (directory / "checkout").iterdir()
        if p.is_file() and p.name.lower().startswith(("license", "copying"))
    ]
    text = "\n".join(p.read_text().lower() for p in license_files)
    markers = {
        "MIT": "permission is hereby granted",
        "BSD-3-Clause": "redistribution and use",
        "BSD-2-Clause": "redistribution and use",
        "Apache-2.0": "apache license",
    }
    if markers[license_spdx] not in text:
        raise Quarantine("head_license_differs_at_base")
    write_json(directory / "issue_sources.json", issues)
    candidate = Candidate(
        task_id=task_id,
        repo=repo,
        family=repository.family,
        pool=repository.pool,
        domain=repository.domain,
        pr_number=number,
        pr_url=pr["html_url"],
        issue_numbers=numbers,
        issue_urls=[issue["url"] for issue in issues],
        base_commit=base,
        fix_commit=fix,
        first_fix_at=cutoff,
        created_at=pr["created_at"],
        problem_statement=problem,
        problem_sha256=sha256(problem),
        license_spdx=license_spdx,
        patch_sha256=sha256(parts.production),
        test_patch_sha256=sha256(parts.tests),
        production_paths=parts.production_paths,
        test_paths=parts.test_paths,
        snapshot_sha256=snapshot_hash,
        license_at_base_sha256=license_hash,
        provenance={
            "collector": "gemma4_agent.data_pipeline",
            "text_source": "original_issue_body",
            "comments_used": False,
            "base_rule": "merged_fix_first_parent",
            "api_base_sha": pr["base"]["sha"],
            "issue_source_sha256": sha256((directory / "issue_sources.json").read_bytes()),
            "manual_ambiguity_review": "pending",
            "benchmark_exposure": "not_audited",
        },
    )
    write_json(directory / "candidate.json", candidate.model_dump(mode="json"))
    return candidate


def collect(
    config: PipelineConfig, root: Path, *, limit: int, queued: bool = False, max_tasks: int = 0
) -> dict[str, Any]:
    if not 1 <= limit <= 300:
        raise ValueError("Pilot limit must be between 1 and 300 PRs per repository")
    freeze(config, root)
    api = GitHub(root / "github-cache")
    completed = 0
    if max_tasks < 0:
        raise ValueError("max_tasks must be nonnegative")
    repositories = config.repositories
    if queued:
        repositories = sorted(repositories, key=lambda repo: sha256(repo.repo.lower()))
    for repository in repositories:
        # Held-out pools are reserved without reading their issues, diffs or test outcomes.
        if repository.pool != "external_dev":
            continue
        if queued:
            index_path = root / "pr-index" / (repository.repo.replace("/", "__") + ".json")
            if not index_path.exists():
                continue
            index = json.loads(index_path.read_text())
            if index["repo"] != repository.repo or index["pool"] != repository.pool:
                raise ValueError("PR index does not match the frozen repository pool")
            rows = index["rows"]
        else:
            rows = api.merged(repository.repo, limit)
        metadata = None
        for row in rows:
            task_id = f"{repository.repo.replace('/', '__')}-{row['number']}"
            status_path = root / "status" / (task_id + ".json")
            if status_path.exists():
                continue
            if max_tasks and completed >= max_tasks:
                return collection_report(root)
            try:
                if metadata is None:
                    metadata = api.query([f"repos/{repository.repo}"])
                candidate = normalize(api, repository, row, metadata, config, root)
                record = {
                    "task_id": task_id,
                    "repo": repository.repo,
                    "stage": "normalized",
                    "reasons": [],
                    "candidate_sha256": sha256(candidate.model_dump_json()),
                }
            except GitHubUnavailable:
                collection_report(root)
                raise
            except (Quarantine, RuntimeError, ValueError) as error:
                record = {
                    "task_id": task_id,
                    "repo": repository.repo,
                    "stage": "quarantine",
                    "reasons": [str(error)],
                }
            write_json(status_path, record)
            completed += 1
            collection_report(root)
            print(
                json.dumps(
                    {"task_id": task_id, "stage": record["stage"], "reasons": record["reasons"]}
                ),
                flush=True,
            )
    return collection_report(root)


def load_candidates(root: Path) -> list[Candidate]:
    return [
        Candidate.model_validate_json(path.read_text())
        for path in sorted((root / "candidates").glob("*/candidate.json"))
    ]


def collection_report(root: Path) -> dict[str, Any]:
    records = [json.loads(path.read_text()) for path in sorted((root / "status").glob("*.json"))]
    result = {
        "listed": len(records),
        "normalized": sum(r["stage"] == "normalized" for r in records),
        "quarantined": sum(r["stage"] == "quarantine" for r in records),
        "reasons": dict(Counter(reason for r in records for reason in r["reasons"])),
        "by_repo": dict(Counter(r["repo"] for r in records)),
        "collection_config_sha256": sha256((root / "config.json").read_bytes()),
    }
    write_json(root / "collection-report.json", result)
    return result
