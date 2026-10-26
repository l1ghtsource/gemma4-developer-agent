import ast
import difflib
import tarfile
from pathlib import Path, PurePosixPath

from unidiff import PatchSet

from gemma4_agent.task_curation.contracts import Repair


def safe_path(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or ".git" in path.parts:
        raise ValueError("Unsafe patch path")
    return str(path)


def patch_files(patch: str) -> list[str]:
    parsed = PatchSet(patch)
    if not parsed:
        raise ValueError("Empty test patch")
    paths = [safe_path(item.path) for item in parsed]
    if len(set(paths)) != len(paths):
        raise ValueError("Repeated file sections")
    return paths


def read_bases(snapshot: Path, paths: list[str]) -> dict[str, str]:
    """Read regular base files without extraction or execution of repository code."""
    wanted = set(paths)
    found = {}
    with tarfile.open(snapshot, "r:*") as archive:
        for member in archive:
            name = member.name
            while name.startswith("./"):
                name = name[2:]
            if name not in wanted:
                continue
            if not member.isfile() or member.size > 2_000_000 or name in found:
                raise ValueError("Test source is nonregular, duplicated or oversized")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("Missing archive member")
            found[name] = stream.read().decode("utf-8")
    return found


def apply_patch(patch: str, bases: dict[str, str]) -> dict[str, str]:
    """Apply exact original hunks with no fuzzy matching or external commands."""
    result = {}
    patch_files(patch)
    for item in PatchSet(patch):
        name = safe_path(item.path)
        if item.is_removed_file or item.is_binary_file:
            raise ValueError("Test deletion/binary changes need a separate adapter")
        if not item.is_added_file and name not in bases:
            raise ValueError("Test base file unavailable: " + name)
        if item.is_added_file and name in bases:
            raise ValueError("Added test already exists")
        lines = bases.get(name, "").splitlines(keepends=True)
        cursor = 0
        output = []
        for hunk in item:
            start = max(hunk.source_start - 1, 0)
            if start < cursor:
                raise ValueError("Overlapping hunks")
            output.extend(lines[cursor:start])
            cursor = start
            for position, line in enumerate(hunk):
                if line.line_type == "\\":
                    continue
                value = line.value
                if position + 1 < len(hunk) and hunk[position + 1].line_type == "\\":
                    value = value.removesuffix("\n")
                if line.is_context or line.is_removed:
                    if cursor >= len(lines) or lines[cursor] != value:
                        raise ValueError("Test hunk does not match frozen base")
                    cursor += 1
                if line.is_context or line.is_added:
                    output.append(value)
        output.extend(lines[cursor:])
        result[name] = "".join(output)
    return result


def derive_repair(
    issue: str, test_patch: str, bases: dict[str, str], repair: Repair
) -> tuple[str, str, list[dict[str, str]]]:
    if not repair.possible:
        raise ValueError("Judge repair declared impossible")
    updated_issue = issue if repair.issue_replacement is None else repair.issue_replacement
    if not updated_issue.strip():
        raise ValueError("Repair erased the issue")
    files = apply_patch(test_patch, bases) if repair.test_edits else {}
    changes = []
    for edit in repair.test_edits:
        name = safe_path(edit.path)
        path = PurePosixPath(name)
        if (
            path.suffix != ".py"
            or path.name in {"conftest.py", "setup.py", "sitecustomize.py"}
            or not (
                "tests" in path.parts
                or "test" in path.parts
                or path.name.startswith("test_")
                or path.name.endswith("_test.py")
            )
        ):
            raise ValueError("Repair path is outside supported Python test files")
        if name not in files or files[name].count(edit.old) != 1 or edit.old == edit.new:
            raise ValueError("Repair edit is ambiguous, unchanged or outside original test files")
        files[name] = files[name].replace(edit.old, edit.new, 1)
        changes.append(edit.model_dump())
    if not repair.test_edits:
        return updated_issue, test_patch, changes
    return updated_issue, validated_test_patch(files, bases), changes


def validated_test_patch(files: dict[str, str], bases: dict[str, str]) -> str:
    """Validate edited files and construct a base-applicable patch without execution."""
    pieces = []
    for name, text in files.items():
        if not text.strip():
            raise ValueError("Repair erased a complete test file")
        if name.endswith(".py"):
            tree = ast.parse(text)
            if not any(isinstance(node, (ast.Assert, ast.Call)) for node in ast.walk(tree)):
                raise ValueError("Repaired Python test has no assertion/call")
        original = bases.get(name, "")
        if text == original:
            continue
        # difflib requires explicit missing-newline markers for valid unified patches.
        diff = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                text.splitlines(keepends=True),
                fromfile="a/" + name if name in bases else "/dev/null",
                tofile="b/" + name,
            )
        )
        pieces.append("diff --git a/" + name + " b/" + name + "\n")
        if name not in bases:
            pieces.append("new file mode 100644\n")
        for line in diff:
            pieces.append(
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            )
    final_patch = "".join(pieces)
    if not final_patch.strip():
        raise ValueError("Repair removed the complete regression patch")
    if apply_patch(final_patch, bases) != {k: v for k, v in files.items() if v != bases.get(k, "")}:
        raise ValueError("Derived patch does not round trip")
    return final_patch
