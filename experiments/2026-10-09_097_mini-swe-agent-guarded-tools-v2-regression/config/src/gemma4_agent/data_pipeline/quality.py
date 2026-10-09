import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from unidiff import PatchSet


class Quarantine(ValueError):
    pass


@dataclass(frozen=True)
class PatchParts:
    production: str
    tests: str
    production_paths: list[str]
    test_paths: list[str]


def is_test(path: str) -> bool:
    value = PurePosixPath(path)
    return value.suffix == ".py" and (
        "tests" in value.parts
        or "test" in value.parts
        or value.name.startswith("test_")
        or value.name.endswith("_test.py")
    )


def safe_path(path: str) -> bool:
    value = PurePosixPath(path)
    return not value.is_absolute() and ".." not in value.parts and ".git" not in value.parts


def path_role(path: str) -> Literal["test", "production", "ignored"]:
    if not safe_path(path):
        raise Quarantine("unsafe_patch_path")
    if path.endswith("conftest.py"):
        raise Quarantine("shared_fixture_change")
    if is_test(path):
        return "test"
    value = PurePosixPath(path)
    if (
        path.endswith(".py")
        and not any(part in {"docs", "examples", "benchmarks", "scripts"} for part in value.parts)
        and value.name not in {"setup.py", "noxfile.py", "sitecustomize.py", "usercustomize.py"}
    ):
        return "production"
    if path.lower().endswith((".md", ".rst", ".txt")) and (
        "docs" in value.parts or value.name.lower().startswith(("readme", "change", "news"))
    ):
        return "ignored"
    raise Quarantine("unclassified_or_protected_change")


def split_patch(diff: str, *, max_files: int, max_lines: int) -> PatchParts:
    if "GIT binary patch" in diff or "Binary files " in diff:
        raise Quarantine("binary_patch")
    files = PatchSet(diff)
    if not files or len(files) > max_files:
        raise Quarantine("file_count")
    if sum(f.added + f.removed for f in files) > max_lines:
        raise Quarantine("large_change")
    production, tests, production_paths, test_paths = [], [], [], []
    for file in files:
        path = file.path
        if not safe_path(path) or (
            file.source_file != "/dev/null" and not safe_path(file.source_file.removeprefix("a/"))
        ):
            raise Quarantine("unsafe_patch_path")
        if file.is_binary_file or file.is_removed_file or file.is_rename:
            raise Quarantine("unsupported_delete_rename_or_binary")
        if not file or path.endswith("conftest.py"):
            raise Quarantine("shared_fixture_change")
        role = path_role(path)
        if role == "test":
            tests.append(str(file))
            test_paths.append(path)
        elif role == "production":
            production.append(str(file))
            production_paths.append(path)
    if not production or not tests:
        raise Quarantine("missing_production_or_test_patch")
    return PatchParts("".join(production), "".join(tests), production_paths, test_paths)


def issue_links(body: str, repo: str) -> list[int]:
    links = set()
    for match in re.finditer(
        r"(?im)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+"
        r"(?:(https://github\.com/[\w.-]+/[\w.-]+/issues/)|(#[ ]?))(\d+)",
        body,
    ):
        prefix, _, number = match.groups()
        if prefix is None or prefix.lower() == f"https://github.com/{repo}/issues/".lower():
            links.add(int(number))
    return sorted(links)


def historical_problem(issues: list[dict[str, Any]], cutoff: str, minimum: int) -> str:
    chunks = []
    for issue in issues:
        if issue["createdAt"] >= cutoff:
            raise Quarantine("issue_created_after_fix")
        if issue.get("lastEditedAt") and issue["lastEditedAt"] >= cutoff:
            raise Quarantine("issue_body_edited_after_fix")
        if not issue.get("body", "").strip():
            raise Quarantine("empty_issue_body")
        title = issue["title"]
        # The API's body edit timestamp does not establish historical title text.
        for event in sorted(
            issue.get("renames", []), key=lambda event: event["createdAt"], reverse=True
        ):
            if event["createdAt"] >= cutoff:
                title = event["previousTitle"]
        text = f"{title}\n\n{issue['body'].strip()}"
        if re.search(
            r"(?im)^diff --git|^\+\+\+ b/|```diff\b|^@@ -|"
            r"^\s*(?:#{1,6}\s+)?(?:suggested fix|fix|solution)\s*:?\s*$|"
            r"\b(?:here is|apply) (?:the )?(?:fix|patch)\b",
            text,
        ):
            raise Quarantine("solution_bearing_issue")
        chunks.append(text)
    result = "\n\n---\n\n".join(chunks)
    if len(result) < minimum:
        raise Quarantine("underspecified_issue")
    return result
