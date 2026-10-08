import json
import queue
import threading
from concurrent.futures import Future
from typing import Any

from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable


class SourceBatcher:
    def __init__(self, api: GitHub) -> None:
        self.api = api
        self.jobs: queue.Queue[tuple[str, Future[Any]] | None] = queue.Queue()
        self.threads = [threading.Thread(target=self.run, daemon=True) for _ in range(4)]
        for thread in self.threads:
            thread.start()

    def fetch(self, fragment: str) -> dict[str, Any] | None:
        future: Future[Any] = Future()
        self.jobs.put((fragment, future))
        return future.result()

    def run(self) -> None:
        while True:
            first = self.jobs.get()
            if first is None:
                return
            batch = [first]
            while len(batch) < 8:
                try:
                    item = self.jobs.get(timeout=0.025)
                except queue.Empty:
                    break
                if item is None:
                    self.jobs.put(None)
                    break
                batch.append(item)
            query = (
                "query { "
                + " ".join(f"t{i}: {fragment}" for i, (fragment, _) in enumerate(batch))
                + " rateLimit { cost remaining resetAt } }"
            )
            try:
                result = self.api.query(["graphql", "-f", f"query={query}"])["data"]
            except Exception as error:
                if not isinstance(error, GitHubUnavailable) or error.kind not in {
                    "not_found",
                    "request",
                    "resource_limit",
                }:
                    for _, future in batch:
                        future.set_exception(error)
                    continue
                # An unavailable reference must not discard unrelated batch members.
                # The transport rejects every partial response before it reaches here.
                for fragment, future in batch:
                    try:
                        node = self.api.query(["graphql", "-f", f"query=query {{ {fragment} }}"])[
                            "data"
                        ]["repository"]
                    except Exception as error:
                        future.set_exception(error)
                    else:
                        future.set_result(node)
            else:
                for i, (_, future) in enumerate(batch):
                    try:
                        node = result[f"t{i}"]
                    except (KeyError, TypeError) as error:
                        future.set_exception(error)
                    else:
                        future.set_result(node)

    def close(self) -> None:
        for _ in self.threads:
            self.jobs.put(None)
        for thread in self.threads:
            thread.join()


def repository_fragment(repo: str, number: int) -> str:
    owner, name = repo.split("/")
    return (
        f"repository(owner:{json.dumps(owner)},name:{json.dumps(name)}) {{ "
        "isFork licenseInfo { spdxId } "
        f"pullRequest(number:{number}) {{ merged author {{ __typename }} "
        "changedFiles body url createdAt mergeCommit { oid } baseRefOid "
        "files(first:13) { nodes { path } pageInfo { hasNextPage } } "
        "commits(first:20) { nodes { commit { oid authoredDate committedDate } } "
        "pageInfo { hasNextPage } } closingIssuesReferences(first:4) { "
        "nodes { number repository { nameWithOwner } title body createdAt lastEditedAt url "
        "timelineItems(first:20,itemTypes:[RENAMED_TITLE_EVENT]) { "
        "nodes { ... on RenamedTitleEvent { createdAt previousTitle currentTitle } } "
        "pageInfo { hasNextPage } } } pageInfo { hasNextPage } } } }"
    )
