import ast
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PERMISSIVE_LICENSES = frozenset(
    {"MIT", "MIT-0", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "Unlicense", "CC0-1.0"}
)
PUBLIC_REPOS = frozenset({"fastapi/fastapi", "Textualize/rich", "psf/requests", "encode/httpx"})
SAMPLE_SALT = "compact-traces-pilot-v1"
INTERFACE_NAME = re.compile(
    r"^\s*(?:Method|Function|Class|Attribute|Property|Constant)\s*:\s*([\w.]+)", re.MULTILINE
)
ADDED_DEFINITION = re.compile(
    r"^\+[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)|^\+(\w+)[ \t]*[:=]", re.MULTILINE
)
REMOVED_DEFINITION = re.compile(
    r"^-[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)|^-(\w+)[ \t]*[:=]", re.MULTILINE
)


@dataclass(frozen=True)
class TaskRecord:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    patch: str
    test_patch: str
    created_at: str
    image_name: str
    test_cmd: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    license: str
    interface: str

    @property
    def repo_dir(self) -> str:
        return "/" + self.repo.split("/", 1)[1]


def node_ids(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = ast.literal_eval(value) if value.lstrip().startswith("[") else [value]
        return tuple(str(item) for item in items)
    return tuple(str(item) for item in value)


def from_row(row: dict[str, Any]) -> TaskRecord:
    config = row.get("install_config") or {}
    return TaskRecord(
        instance_id=row["instance_id"],
        repo=row["repo"],
        base_commit=row["base_commit"],
        problem_statement=row.get("problem_statement") or "",
        patch=row.get("patch") or "",
        test_patch=row.get("test_patch") or "",
        created_at=str(row.get("created_at") or ""),
        image_name=row.get("image_name") or "",
        test_cmd=config.get("test_cmd") or "",
        fail_to_pass=node_ids(row.get("FAIL_TO_PASS")),
        pass_to_pass=node_ids(row.get("PASS_TO_PASS")),
        license=row.get("license") or "",
        interface=row.get("interface") or "",
    )


def new_definitions(patch: str) -> set[str]:
    added = {first or second for first, second in ADDED_DEFINITION.findall(patch)}
    removed = {first or second for first, second in REMOVED_DEFINITION.findall(patch)}
    return added - removed


def unguessable_names(task: TaskRecord) -> set[str]:
    """Public names the hidden tests need that the issue never mentions."""
    named = {part for match in INTERFACE_NAME.findall(task.interface) for part in match.split(".")}
    required = {name for name in named if not name.startswith("_")} & new_definitions(task.patch)
    return {name for name in required if name not in task.problem_statement}


def repository_name(repo: str) -> str:
    """Lowercase name without the owner: held-out repositories also exist under older owners."""
    return repo.lower().rsplit("/", 1)[-1]


def rejection_reason(row: dict[str, Any], excluded_repos: set[str]) -> str | None:
    config = row.get("install_config") or {}
    meta = (row.get("meta") or {}).get("llm_metadata") or {}
    if row.get("language") != "python" or config.get("log_parser") != "parse_log_pytest":
        return "not_python_pytest"
    if row.get("license") not in PERMISSIVE_LICENSES:
        return "license"
    held_out = {repository_name(repo) for repo in excluded_repos | PUBLIC_REPOS}
    if repository_name(row["repo"]) in held_out:
        return "excluded_repository"
    if (
        any((meta.get("detected_issues") or {}).values())
        or meta.get("intent_completeness") != "complete"
        or meta.get("test_alignment_issues")
        or not node_ids(row.get("FAIL_TO_PASS"))
    ):
        return "quality"
    if unguessable_names(from_row(row)):
        return "unguessable_names"
    return None


def sample_rank(instance_id: str, salt: str = SAMPLE_SALT) -> str:
    return hashlib.sha256(f"{salt}:{instance_id}".encode()).hexdigest()


def select_tasks(
    rows: Iterable[dict[str, Any]],
    excluded_repos: set[str],
    *,
    size: int = 300,
    per_repo: int = 3,
    only: frozenset[str] = frozenset(),
    salt: str = SAMPLE_SALT,
    excluded_names: frozenset[str] = frozenset(),
) -> tuple[list[TaskRecord], dict[str, int]]:
    funnel: dict[str, int] = {"input": 0}
    eligible: list[TaskRecord] = []
    for row in rows:
        if only and row["instance_id"] not in only:
            continue
        funnel["input"] += 1
        reason = rejection_reason(row, excluded_repos)
        if reason is None and repository_name(row["repo"]) in excluded_names:
            reason = "seen_repository"
        if reason is None:
            eligible.append(from_row(row))
        else:
            funnel[reason] = funnel.get(reason, 0) + 1
    funnel["eligible"] = len(eligible)
    selected: list[TaskRecord] = []
    per: dict[str, int] = {}
    for task in sorted(eligible, key=lambda item: sample_rank(item.instance_id, salt)):
        if len(selected) == size:
            break
        if per.get(task.repo, 0) < per_repo:
            per[task.repo] = per.get(task.repo, 0) + 1
            selected.append(task)
    funnel["selected"] = len(selected)
    return selected, funnel


def campaign_repositories(tasks_file: Path) -> frozenset[str]:
    """Repository names of a campaign's tasks, owner-insensitive, for excluding them later."""
    return frozenset(repository_name(task.repo) for task in read_tasks(tasks_file).values())


def excluded_repositories(manifest: Path) -> set[str]:
    return {item["repo"] for item in json.loads(manifest.read_text())["metadata"]}


def organizer_row(task: TaskRecord, hint: str = "") -> dict[str, str]:
    """Solver-side row: the gold patch and tests never enter container A.

    Only a hinted rollout passes a hint; swegemma renders it as the `## Hints:` prompt section.
    """
    return {
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base_commit": task.base_commit,
        "problem_statement": task.problem_statement,
        "hints_text": hint,
        "patch": "",
        "test_patch": "",
        "created_at": task.created_at,
    }


def write_tasks(path: Path, tasks: list[TaskRecord]) -> None:
    path.write_text("".join(json.dumps(asdict(task)) + "\n" for task in tasks))


def read_tasks(path: Path) -> dict[str, TaskRecord]:
    tasks: dict[str, TaskRecord] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            values = json.loads(line)
            values["fail_to_pass"] = tuple(values["fail_to_pass"])
            values["pass_to_pass"] = tuple(values["pass_to_pass"])
            tasks[values["instance_id"]] = TaskRecord(**values)
    return tasks


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    import pyarrow.parquet as parquet  # ty: ignore[unresolved-import]

    return parquet.read_table(path).to_pylist()
