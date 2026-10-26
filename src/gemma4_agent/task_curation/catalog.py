import re
from collections import defaultdict
from typing import Any

from gemma4_agent.task_curation.contracts import identity, sha_text


def pr_key(task: dict[str, Any]) -> str | None:
    repo = task["repo"].lower()
    value = task["instance_id"].lower()
    value = re.sub(r"^[nxrs]_", "", value)
    match = re.fullmatch(re.escape(repo.replace("/", "__")) + r"-(\d+)(?:_.*)?", value)
    if not match:
        match = re.search(r"\.pr_(\d+)$", value)
    return repo + ":pr:" + match.group(1) if match else None


def words(value: str) -> list[str]:
    return re.findall(r"\w+", value.lower())


def shingles(value: str) -> set[tuple[str, ...]]:
    tokens = words(value)
    return (
        {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)} if len(tokens) >= 25 else set()
    )


def changed_code(patch: str) -> str:
    return "\n".join(
        line
        for line in patch.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    )


def deduplicate(entries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic connected components; any protected member excludes its component."""
    parents = list(range(len(entries)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    edges = []
    index: dict[str, int] = {}
    near_index: dict[str, list[int]] = defaultdict(list)
    features = []
    for i, entry in enumerate(entries):
        row = entry["task"]
        repo = row["repo"].lower()
        issue = row["problem_statement"]
        code = changed_code(row["patch"])
        keys = [
            "row:" + identity([repo, row["base_commit"], issue, row["patch"], row["test_patch"]])
        ]
        pr = pr_key(row)
        if pr:
            keys.append(pr)
        if row["patch"].strip():
            keys.append(repo + ":patch:" + sha_text(row["patch"]))
        if len(words(issue)) >= 25 and len(words(code)) >= 25:
            keys.append("issue-code:" + identity([words(issue), words(code)]))
        for key in keys:
            if key in index:
                j = index[key]
                parents[root(i)] = root(j)
                edges.append({"left": i, "right": j, "reason": key.split(":")[0]})
            else:
                index[key] = i
        issue_features, code_features = shingles(issue), shingles(code)
        features.append((issue_features, code_features))
        for j in near_index[repo]:
            a, b = features[j]
            if not all([a, b, issue_features, code_features]):
                continue
            issue_similarity = len(a & issue_features) / len(a | issue_features)
            code_similarity = len(b & code_features) / len(b | code_features)
            if issue_similarity >= 0.85 and code_similarity >= 0.85:
                parents[root(i)] = root(j)
                edges.append(
                    {
                        "left": i,
                        "right": j,
                        "reason": "near_issue_and_code",
                        "issue_jaccard": issue_similarity,
                        "code_jaccard": code_similarity,
                    }
                )
        near_index[repo].append(i)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(entries)):
        groups[root(i)].append(i)
    kept, report = [], []
    for members in groups.values():
        representative = members[0]
        exclusions = sorted(
            {entries[i]["exclusion"] for i in members if entries[i].get("exclusion")}
        )
        aliases = [
            {
                "task_id": entries[i]["task_id"],
                "provenance": entries[i]["provenance"],
                "row_sha256": identity(entries[i]["task"]),
            }
            for i in members
        ]
        component = identity(aliases)
        entry = {**entries[representative], "duplicate_component": component, "aliases": aliases}
        if not exclusions:
            kept.append(entry)
        report.append(
            {
                "component": component,
                "representative": entry["task_id"],
                "members": aliases,
                "exclusions": exclusions,
                "candidate": not exclusions,
            }
        )
    return kept, [{"components": report, "edges": edges}]
