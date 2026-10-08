from typing import Any

from gemma4_agent.data_pipeline.github import GitHub
from gemma4_agent.data_pipeline.quality import Quarantine
from gemma4_agent.data_pipeline.source_batch import repository_fragment


class TaskGitHub(GitHub):
    def __init__(self, api: GitHub, repo: str, number: int, node: dict[str, Any]) -> None:
        self.api = api
        self.repo = repo
        self.number = number
        self.node = node
        self.cache = api.cache
        self.pr = node["pullRequest"]
        if self.pr is None:
            raise Quarantine("source_unavailable")

    @classmethod
    def fetch(cls, api: GitHub, repo: str, number: int) -> "TaskGitHub":
        fragment = repository_fragment(repo, number)
        fetch = getattr(api, "fetch_task_node", None)
        if fetch is not None:
            node = fetch(fragment)
        else:
            query = f"query {{ {fragment} }}"
            node = api.query(["graphql", "-f", f"query={query}"])["data"]["repository"]
        if node is None:
            raise Quarantine("source_unavailable")
        return cls(api, repo, number, node)

    def metadata(self) -> dict[str, Any]:
        return {
            "fork": self.node["isFork"],
            "license": {"spdx_id": (self.node["licenseInfo"] or {}).get("spdxId")},
        }

    def query(self, args: list[str]) -> Any:
        if args == [f"repos/{self.repo}/pulls/{self.number}"]:
            pr = self.pr
            return {
                "merged": pr["merged"],
                "user": {"type": (pr["author"] or {}).get("__typename", "User")},
                "changed_files": pr["changedFiles"],
                "body": pr["body"],
                "merge_commit_sha": (pr["mergeCommit"] or {}).get("oid"),
                "html_url": pr["url"],
                "created_at": pr["createdAt"],
                "base": {"sha": pr["baseRefOid"]},
            }
        return self.api.query(args)

    def pages(self, endpoint: str) -> list[dict[str, Any]]:
        prefix = f"repos/{self.repo}/pulls/{self.number}/"
        if endpoint == prefix + "files" and not self.pr["files"]["pageInfo"]["hasNextPage"]:
            return [{"filename": item["path"]} for item in self.pr["files"]["nodes"]]
        if endpoint == prefix + "commits" and not self.pr["commits"]["pageInfo"]["hasNextPage"]:
            return [
                {
                    "sha": item["commit"]["oid"],
                    "commit": {
                        "author": {"date": item["commit"]["authoredDate"]},
                        "committer": {"date": item["commit"]["committedDate"]},
                    },
                }
                for item in self.pr["commits"]["nodes"]
            ]
        return self.api.pages(endpoint)

    def linked_issues(self, repo: str, number: int) -> list[int]:
        connection = self.pr["closingIssuesReferences"]
        if connection["pageInfo"]["hasNextPage"]:
            return self.api.linked_issues(repo, number)
        for issue in connection["nodes"]:
            if issue["repository"]["nameWithOwner"].lower() != repo.lower():
                raise Quarantine("cross_repo_issue")
        return [issue["number"] for issue in connection["nodes"]]

    def issue(self, repo: str, number: int) -> dict[str, Any]:
        for issue in self.pr["closingIssuesReferences"]["nodes"]:
            if (
                issue["number"] != number
                or issue["repository"]["nameWithOwner"].lower() != repo.lower()
            ):
                continue
            timeline = issue["timelineItems"]
            if timeline["pageInfo"]["hasNextPage"]:
                break
            return {
                **{
                    key: value
                    for key, value in issue.items()
                    if key not in {"repository", "timelineItems"}
                },
                "renames": timeline["nodes"],
            }
        return self.api.issue(repo, number)
