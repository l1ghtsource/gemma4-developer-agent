import importlib
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.models import sha256, write_json
from gemma4_agent.data_pipeline.quality import Quarantine


class GitHubUnavailable(RuntimeError):
    def __init__(self, message: str, *, kind: str = "unknown") -> None:
        super().__init__(message)
        self.kind = kind


class GitHub:
    def __init__(self, cache: Path) -> None:
        self.cache = cache

    def query(self, args: list[str]) -> Any:
        key = sha256(json.dumps(args))
        path = self.cache / (key + ".json")
        if path.exists():
            envelope = json.loads(path.read_text())
            if sha256(json.dumps(envelope["response"], sort_keys=True)) != envelope["sha256"]:
                raise ValueError("GitHub cache integrity failure")
            return envelope["response"]
        for attempt in range(3):
            try:
                result = subprocess.run(
                    ["gh", "api", *args], capture_output=True, text=True, timeout=60, check=False
                )
            except subprocess.TimeoutExpired:
                if attempt == 2:
                    raise GitHubUnavailable("GitHub request timeout", kind="transient") from None
                continue
            if result.returncode == 0:
                break
            try:
                failure = json.loads(result.stdout)
            except ValueError:
                failure = {}
            messages = " ".join(
                str(error.get("message", "")) for error in failure.get("errors", [])
            )
            messages += " " + str(failure.get("message", ""))
            if "resource limit" in (result.stderr + messages).lower():
                raise GitHubUnavailable("GraphQL query resource limit", kind="resource_limit")
            if "rate limit" in (result.stderr + messages).lower():
                raise GitHubUnavailable(
                    "GitHub rate limit; resume this run after reset", kind="rate_limit"
                )
            if failure.get("errors") and all(
                error.get("type") == "NOT_FOUND" for error in failure["errors"]
            ):
                raise GitHubUnavailable("GitHub reference not found", kind="not_found")
            kind = (
                "transient"
                if any(
                    value in result.stderr.lower()
                    for value in ("500", "502", "503", "504", "connecting", "timeout")
                )
                else "unknown"
            )
            if kind == "transient" or attempt == 2:
                raise GitHubUnavailable(
                    "GitHub read failed; check authentication or query limits", kind=kind
                )
            time.sleep(2**attempt)
        try:
            data = json.loads(result.stdout)
        except ValueError:
            raise GitHubUnavailable(
                "GitHub returned a non-JSON response", kind="transient"
            ) from None
        if isinstance(data, dict) and data.get("errors"):
            kind = (
                "resource_limit"
                if any(
                    "resource limit" in str(error.get("message", "")).lower()
                    for error in data["errors"]
                )
                else "transient"
                if any(error.get("type") == "INTERNAL" for error in data["errors"])
                else "not_found"
                if all(error.get("type") == "NOT_FOUND" for error in data["errors"])
                else "unknown"
            )
            raise GitHubUnavailable(
                "GraphQL returned errors; partial responses cannot be used", kind=kind
            )
        write_json(
            path,
            {
                "args": args,
                "response": data,
                "sha256": sha256(json.dumps(data, sort_keys=True)),
                "fetched_at_unix": time.time(),
            },
        )
        return data

    def pages(self, endpoint: str) -> list[dict[str, Any]]:
        rows = []
        for page in range(1, 101):
            data = self.query([f"{endpoint}?per_page=100&page={page}"])
            if not isinstance(data, list):
                raise ValueError("Expected a paginated list")
            rows.extend(data)
            if len(data) < 100:
                return rows
        raise Quarantine("pagination_limit")

    def merged(self, repo: str, limit: int) -> list[dict[str, Any]]:
        path = self.cache / f"merged-{repo.replace('/', '__')}-{limit}.json"
        if path.exists():
            return json.loads(path.read_text())
        # Reuse the released collector; hydrate selected rows with complete REST/GraphQL data.
        upstream = importlib.import_module("repo2rlenv.github")
        owner, name = repo.split("/")
        rows = [asdict(row) for row in upstream.list_merged_prs(owner, name, limit=limit)]
        write_json(path, rows)
        return rows

    def linked_issues(self, repo: str, number: int) -> list[int]:
        owner, name = repo.split("/")
        cursor: str | None = None
        numbers = []
        while True:
            after = f",after:{json.dumps(cursor)}" if cursor else ""
            query = (
                f"query {{ repository(owner:{json.dumps(owner)},name:{json.dumps(name)}) {{ "
                f"pullRequest(number:{number}) {{ closingIssuesReferences(first:100{after}) {{ "
                "nodes { number repository { nameWithOwner } } "
                "pageInfo { hasNextPage endCursor } } } } }"
            )
            connection = self.query(["graphql", "-f", f"query={query}"])["data"]["repository"][
                "pullRequest"
            ]["closingIssuesReferences"]
            for node in connection["nodes"]:
                if node["repository"]["nameWithOwner"].lower() != repo.lower():
                    raise Quarantine("cross_repo_issue")
                numbers.append(node["number"])
            if not connection["pageInfo"]["hasNextPage"]:
                return sorted(set(numbers))
            cursor = connection["pageInfo"]["endCursor"]

    def issue(self, repo: str, number: int) -> dict[str, Any]:
        owner, name = repo.split("/")
        cursor: str | None = None
        renames = []
        while True:
            after = f",after:{json.dumps(cursor)}" if cursor else ""
            query = (
                f"query {{ repository(owner:{json.dumps(owner)},name:{json.dumps(name)}) {{ "
                f"issue(number:{number}) {{ number title body createdAt lastEditedAt url "
                f"timelineItems(first:100,itemTypes:[RENAMED_TITLE_EVENT]{after}) {{ "
                "nodes { ... on RenamedTitleEvent { createdAt previousTitle currentTitle } } "
                "pageInfo { hasNextPage endCursor } } } } }"
            )
            try:
                issue = self.query(["graphql", "-f", f"query={query}"])["data"]["repository"][
                    "issue"
                ]
            except GitHubUnavailable as error:
                if error.kind == "not_found":
                    raise Quarantine("linked_reference_not_issue") from error
                raise
            if issue is None:
                raise Quarantine("linked_reference_not_issue")
            timeline = issue.pop("timelineItems")
            renames.extend(timeline["nodes"])
            if not timeline["pageInfo"]["hasNextPage"]:
                return {**issue, "renames": renames}
            cursor = timeline["pageInfo"]["endCursor"]
