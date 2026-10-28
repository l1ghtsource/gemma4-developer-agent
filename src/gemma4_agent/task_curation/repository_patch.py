from unidiff import PatchSet

from gemma4_agent.task_curation.patches import safe_path
from gemma4_agent.task_curation.repository import RepositoryAccessError, Snapshot


def production_overlay(patch: str, snapshot: Snapshot) -> dict[str, str | None]:
    """Apply text production hunks, including deletion/rename, to a virtual view."""
    parsed = PatchSet(patch)
    if not parsed:
        raise RepositoryAccessError("Empty reference production patch")
    overlay: dict[str, str | None] = {}
    for item in parsed:
        if item.is_binary_file:
            raise RepositoryAccessError("Binary reference patch requires native validation")
        source = None if item.is_added_file else safe_path(item.source_file.removeprefix("a/"))
        target = None if item.is_removed_file else safe_path(item.target_file.removeprefix("b/"))
        if target in overlay or (source != target and source in overlay):
            raise RepositoryAccessError("Conflicting production patch paths")
        if target != source and target in snapshot.members:
            raise RepositoryAccessError("Reference patch target already exists")
        before = snapshot.text(source) if source is not None else ""
        lines = before.splitlines(keepends=True)
        cursor = 0
        output = []
        for hunk in item:
            start = hunk.source_start if hunk.source_length == 0 else max(hunk.source_start - 1, 0)
            if start < cursor or start > len(lines):
                raise RepositoryAccessError("Invalid reference hunk position")
            output.extend(lines[cursor:start])
            cursor = start
            for index, line in enumerate(hunk):
                if line.line_type == "\\":
                    continue
                text = line.value
                if index + 1 < len(hunk) and hunk[index + 1].line_type == "\\":
                    text = text.removesuffix("\n")
                if line.is_context or line.is_removed:
                    if cursor >= len(lines) or lines[cursor] != text:
                        raise RepositoryAccessError("Reference hunk differs from frozen base")
                    cursor += 1
                if line.is_context or line.is_added:
                    output.append(text)
        output.extend(lines[cursor:])
        after = "".join(output)
        if target is None and after:
            raise RepositoryAccessError("Deletion patch leaves source content")
        if source is not None and source != target:
            overlay[source] = None
        if target is not None:
            overlay[target] = after
    return overlay
