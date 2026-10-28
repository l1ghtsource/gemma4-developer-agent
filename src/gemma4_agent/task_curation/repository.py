import tarfile
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import Any

from gemma4_agent.task_curation.contracts import identity, sha_file, sha_text
from gemma4_agent.task_curation.patches import safe_path


class RepositoryAccessError(ValueError):
    pass


def test_path(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool({"test", "tests", "testing"} & set(path.parts))
        or path.name == "conftest.py"
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
    )


class Snapshot:
    """Index frozen source without extraction, imports, link traversal or execution."""

    max_file_bytes = 8_000_000

    def __init__(self, path: Path, expected_sha256: str) -> None:
        if sha_file(path) != expected_sha256:
            raise RepositoryAccessError("Snapshot hash changed")
        self.sha256 = expected_sha256
        self.resources = ExitStack()
        self.archive = self.resources.enter_context(tarfile.open(path, "r:*"))  # noqa: SIM115 -- owned by ExitStack until close
        self.members: dict[str, tarfile.TarInfo] = {}
        self.cache: OrderedDict[str, str] = OrderedDict()
        try:
            for member in self.archive:
                if member.isdir():
                    continue
                if ".git" in PurePosixPath(member.name).parts:
                    continue
                name = safe_path(member.name)
                if name in self.members:
                    raise RepositoryAccessError("Duplicate snapshot path: " + name)
                self.members[name] = member
                if len(self.members) > 200_000:
                    raise RepositoryAccessError("Snapshot file index exceeds supported size")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.resources.close()

    def describe(self, name: str) -> dict[str, Any]:
        member = self.members[name]
        return {
            "path": name,
            "bytes": member.size,
            "kind": "regular" if member.isfile() else "link_or_special",
            "access": "readable_text_if_utf8"
            if member.isfile() and member.size <= self.max_file_bytes
            else "unsupported_nonregular_or_oversized",
        }

    def text(self, name: str) -> str:
        name = safe_path(name)
        if name not in self.members:
            raise RepositoryAccessError("Path does not exist in this snapshot: " + name)
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        member = self.members[name]
        if not member.isfile() or member.size > self.max_file_bytes:
            raise RepositoryAccessError("Nonregular or oversized source: " + name)
        stream = self.archive.extractfile(member)
        if stream is None:
            raise RepositoryAccessError("Cannot read snapshot member: " + name)
        try:
            with stream:
                text = stream.read().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RepositoryAccessError("Source is not UTF-8 text: " + name) from exc
        self.cache[name] = text
        if len(self.cache) > 8:
            self.cache.popitem(last=False)
        return text


class RepositoryView:
    """Expose one stage's source view; never store hidden gold in the test view."""

    def __init__(
        self,
        snapshot: Snapshot,
        overlay: Mapping[str, str | None],
        *,
        label: str,
        hidden: set[str] | None = None,
        hide_tests: bool = False,
    ) -> None:
        self.snapshot = snapshot
        self.overlay = {safe_path(p): text for p, text in overlay.items()}
        self.label = label
        self.hidden = hidden or set()
        self.hide_tests = hide_tests
        self.reads: dict[tuple[str, str], list[tuple[int, int]]] = {}
        self.searched = False
        self.sha256 = identity(
            {
                "snapshot": snapshot.sha256,
                "overlay": {
                    p: sha_text(t) if t is not None else None for p, t in self.overlay.items()
                },
                "hidden": sorted(self.hidden),
                "hide_tests": hide_tests,
                "label": label,
            }
        )

    def visible(self, name: str) -> bool:
        return name not in self.hidden and not (self.hide_tests and test_path(name))

    def paths(self, version: str = "current") -> list[str]:
        if version not in {"base", "current"}:
            raise RepositoryAccessError("Version must be base or current")
        names = set(self.snapshot.members)
        if version == "current":
            names.update(self.overlay)
            names.difference_update(p for p, text in self.overlay.items() if text is None)
        return sorted(p for p in names if self.visible(p))

    def text(self, path: str, version: str) -> str:
        path = safe_path(path)
        if not self.visible(path):
            raise RepositoryAccessError("Path is not available in this review view")
        if version not in {"base", "current"}:
            raise RepositoryAccessError("Version must be base or current")
        if version == "current" and path in self.overlay:
            text = self.overlay[path]
            if text is None:
                raise RepositoryAccessError("Path was deleted in the current view")
            return text
        return self.snapshot.text(path)

    def list_files(self, prefix: str, cursor: int) -> dict[str, Any]:
        paths = [p for p in self.paths() if p.startswith(prefix)]
        page = paths[cursor : cursor + 100]
        rows = [
            {"path": p, "bytes": len(self.text(p, "current").encode()), "kind": "current_overlay"}
            if p in self.overlay
            else self.snapshot.describe(p)
            for p in page
        ]
        return {
            "files": rows,
            "total": len(paths),
            "next_cursor": cursor + len(page) if cursor + len(page) < len(paths) else None,
        }

    def read_file(self, path: str, version: str, offset: int, limit: int) -> dict[str, Any]:
        path = safe_path(path)
        text = self.text(path, version)
        if offset > len(text):
            raise RepositoryAccessError("Offset exceeds file length")
        end = min(len(text), offset + limit)
        self.reads.setdefault((version, path), []).append((offset, end))
        return {
            "path": path,
            "version": version,
            "sha256": sha_text(text),
            "content": text[offset:end],
            "offset": offset,
            "start_line": text.count("\n", 0, offset) + 1,
            "start_column": offset - text.rfind("\n", 0, offset),
            "next_offset": end if end < len(text) else None,
            "total_chars": len(text),
        }

    def search_text(self, query: str, prefix: str, version: str, cursor: int) -> dict[str, Any]:
        paths = [p for p in self.paths(version) if p.startswith(prefix)]
        matches = []
        unavailable = []
        scanned_chars = 0
        index = cursor
        while index < len(paths) and index - cursor < 200 and scanned_chars < 2_000_000:
            path = paths[index]
            index += 1
            try:
                text = self.text(path, version)
            except RepositoryAccessError as exc:
                unavailable.append({"path": path, "reason": str(exc)})
                continue
            scanned_chars += len(text)
            position = text.find(query)
            if position >= 0:
                matches.append({"path": path, "offset": position, "sha256": sha_text(text)})
            if len(matches) == 50:
                break
        self.searched = True
        return {
            "matches": matches,
            "match_scope": "First literal occurrence per matching file; read files for context",
            "unavailable": unavailable,
            "files_scanned": index - cursor,
            "next_cursor": index if index < len(paths) else None,
            "version": version,
        }

    def fully_read(self, version: str, path: str) -> bool:
        ranges = sorted(self.reads.get((version, path), []))
        if not ranges:
            return False
        end = 0
        for start, stop in ranges:
            if start > end:
                return False
            end = max(end, stop)
        return end == len(self.text(path, version))
