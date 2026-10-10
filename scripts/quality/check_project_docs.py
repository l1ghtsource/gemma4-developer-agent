#!/usr/bin/env python3
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from scripts import ROOT


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prose_lines(text: str) -> list[str]:
    """Exclude fenced examples from Markdown navigation checks."""
    lines = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            token = marker[1]
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = ""
            continue
        if not fence:
            lines.append(line)
    return lines


def local_targets(text: str) -> list[str]:
    targets = []
    for value in re.findall(r"\]\((<[^>]+>|[^)]+)\)", "\n".join(prose_lines(text))):
        target = value[1:-1] if value.startswith("<") else value.split()[0]
        if not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target):
            targets.append(target)
    return targets


def heading_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    for line in prose_lines(text):
        heading = re.match(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if heading is None:
            continue
        title = re.sub(r"!?\[([^]]+)\]\([^)]*\)", r"\1", heading[1])
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        candidate = slug
        count = 0
        while candidate in anchors:
            count += 1
            candidate = f"{slug}-{count}"
        anchors.add(candidate)
    return anchors


def link_source(path: Path, root: Path) -> Path:
    """Frozen config copies keep links relative to the original repository input."""
    parts = path.relative_to(root).parts
    if parts[0] == "experiments":
        if len(parts) > 5 and parts[2] == "registrations" and parts[4] == "source":
            return root.joinpath(*parts[5:])
        for index, part in enumerate(parts):
            if part == "config" or part.endswith("_inputs"):
                relative = parts[index + 1 :]
                if relative[:1] == ("source",):
                    relative = relative[1:]
                return root.joinpath(*relative)
    return path


def link_errors(path: Path, *, source: Path | None = None) -> list[str]:
    errors = []
    base = source or path
    for target in local_targets(path.read_text()):
        name, _, fragment = target.partition("#")
        destination = (base.parent / unquote(name)).resolve() if name else base
        if not destination.exists():
            errors.append(f"Broken local link in {path}: {target}")
        elif (
            fragment
            and destination.suffix == ".md"
            and unquote(fragment) not in heading_anchors(destination.read_text())
        ):
            errors.append(f"Broken Markdown anchor in {path}: {target}")
    return errors


def unreachable_resources(skill: Path) -> list[Path]:
    skill = skill.resolve()
    pending = [skill / "SKILL.md"]
    reached: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in reached or not path.is_file():
            continue
        reached.add(path)
        for target in local_targets(path.read_text()):
            destination = (path.parent / unquote(target.split("#")[0])).resolve()
            if destination.is_relative_to(skill) and destination.suffix == ".md":
                pending.append(destination)
    return sorted(set(skill.rglob("*.md")) - reached)


def discussion_errors(root: Path) -> tuple[list[str], dict[str, Any]]:
    index_doc = root / "about_task/discussions_index.md"
    manifests = [
        index_doc.parent / target
        for target in local_targets(index_doc.read_text())
        if target.startswith("discussions_snapshot/") and target.endswith("/manifest.json")
    ]
    if len(manifests) != 1:
        raise ValueError("Discussion index must link one active snapshot manifest")
    snapshot = manifests[0].parent
    coverage = json.loads(manifests[0].read_text())
    index = json.loads((snapshot / "index.json").read_text())
    errors = link_errors(index_doc)
    if not coverage["complete_api_visible_snapshot"] or not coverage["inventory_stable"]:
        errors.append("Discussion snapshot is not complete/stable")
    for key in (
        "missing_topic_ids",
        "failed_topic_ids",
        "empty_body_topic_ids",
        "comment_count_mismatch_ids",
    ):
        if coverage[key]:
            errors.append(f"Discussion coverage has outstanding {key}")
    for path in (snapshot / "index.json", root / "about_task/discussions_index.json"):
        if digest(path) != coverage["index_sha256"]:
            errors.append(f"Discussion inventory checksum mismatch: {path.relative_to(root)}")
    ids = {str(row["id"]) for row in index}
    if ids != set(coverage["topics"]) or len(index) != len(ids):
        errors.append("Discussion inventory and fetched topic IDs differ")
    prefix = f"discussions_snapshot/{snapshot.name}/"
    cached_links = [
        target
        for target in local_targets(index_doc.read_text())
        if target.startswith(prefix) and target.endswith("/topic.json")
    ]
    if set(cached_links) != {f"{prefix}{iid}/topic.json" for iid in ids} or len(
        cached_links
    ) != len(ids):
        errors.append(
            "Discussion Markdown lookup does not cover every inventory topic exactly once"
        )
    for key in ("api_visible_topics", "fetched_topics"):
        if coverage[key] != len(ids):
            errors.append(f"Discussion count mismatch: {key}")
    total_comments = 0
    for iid, record in coverage["topics"].items():
        for kind in ("topic", "comments"):
            path = snapshot / iid / (kind + ".json")
            if not path.is_file() or digest(path) != record[kind + "_sha256"]:
                errors.append(f"Discussion source checksum mismatch: {iid}/{kind}")
        fetch = snapshot / iid / "fetch.json"
        if not fetch.is_file() or json.loads(fetch.read_text()) != record:
            errors.append(f"Discussion fetch metadata mismatch: {iid}")
        if not record["pagination_exhausted"] or not record["body_present"] or record["error"]:
            errors.append(f"Discussion topic incomplete: {iid}")
        total_comments += record["unique_comment_count"]
    if total_comments != coverage["unique_comments"]:
        errors.append("Discussion comment total mismatch")
    return errors, coverage


def experiment_errors(root: Path) -> list[str]:
    errors = []
    allowed = {"evaluation", "dataset_build", "trace_collection", "training", "prompt_search"}
    for run in sorted((root / "experiments").iterdir()):
        if not run.is_dir() or run.name == "_splits":
            continue
        registration = run / "run.json"
        if not registration.is_file():
            errors.append(f"Research experiment has no registration: {run.name}")
            continue
        value = json.loads(registration.read_text())
        if value.get("run_type") not in allowed or value.get("eval_protocol") in {
            "smoke",
            "gold_all",
        }:
            errors.append(f"Technical diagnostic belongs in .runtime/diagnostics: {run.name}")
        if not value.get("hypothesis") or not value.get("single_change"):
            errors.append(f"Research experiment needs a hypothesis and intended change: {run.name}")
    return errors


def maintained_file(path: Path, root: Path) -> bool:
    """Raw frozen upstream sources and execution evidence keep their original text."""
    if path.name.startswith("._"):
        # AppleDouble sidecars in frozen inputs are binary filesystem metadata.
        return False
    parts = path.relative_to(root).parts
    if len(parts) < 3 or parts[0] != "experiments":
        return True
    if parts[2] in {"artifacts", "logs"}:
        return False
    if parts[2] == "config" and len(parts) > 3:
        if parts[3:5] == ("submission", "prompts"):
            # Frozen native instructions can contain illustrative repository links.
            return False
        return parts[3] not in {
            "upstream",
            "backend",
            "assets",
            "model-tokenizer.json",
            "serving-overlay",
        }
    return True


def check() -> dict[str, Any]:
    paths = {
        ROOT / p
        for p in (
            "AGENTS.md",
            "README.md",
            "skills/README.md",
            "runtime/README.md",
            "about_task/README.md",
            "about_task/gpt_research/deep-research-report.md",
        )
    }
    for directory in ("skills", "experiments", "src", "configs", "scripts", "tests"):
        paths.update(
            p
            for p in (ROOT / directory).rglob("*")
            if p.suffix in (".md", ".py", ".json", ".jsonl", ".txt")
            and p.is_file()
            and maintained_file(p, ROOT)
        )
    # Cached official pages and forum titles are original source data.
    source_pages = {"overview.md", "data-description.md", "rules.md", "discussions_index.md"}
    paths.update(
        p
        for p in (ROOT / "about_task").rglob("*.md")
        if "discussions_snapshot" not in p.parts and p.name not in source_pages
    )
    errors = experiment_errors(ROOT)
    for path in sorted(paths):
        text = path.read_text()
        if (
            path.suffix == ".py"
            and "experiments" not in path.relative_to(ROOT).parts
            and ast.get_docstring(ast.parse(text)) is not None
        ):
            errors.append(f"Module docstring in maintained Python file: {path.relative_to(ROOT)}")
        if re.search(r"[\u0400-\u04ff]", text):
            errors.append(f"Non-English Cyrillic in maintained file: {path.relative_to(ROOT)}")
        if path.suffix == ".md":
            errors.extend(link_errors(path, source=link_source(path, ROOT)))

    skill = ROOT / "skills/gemma4-developer-agent"
    discovery = ROOT / ".agents/skills/gemma4-developer-agent"
    if not discovery.is_symlink() or discovery.resolve() != skill.resolve():
        errors.append("Repo skill discovery link does not point to the canonical skill")
    for path in unreachable_resources(skill):
        errors.append(f"Unreachable skill resource: {path.relative_to(ROOT)}")

    active_split = (
        "cv_v2" if (ROOT / "experiments/_splits/cv_v2/manifest.json").exists() else "cv_v1"
    )
    split = ROOT / "experiments/_splits" / active_split
    manifest = json.loads((split / "manifest.json").read_text())
    if manifest["split_id"] != active_split or not manifest["frozen"]:
        errors.append("Active split is not frozen " + active_split)
    for name, expected in manifest["files_sha256"].items():
        if digest(split / name) != expected:
            errors.append(f"Split ID checksum mismatch: {name}")

    source_errors, coverage = discussion_errors(ROOT)
    errors.extend(source_errors)
    if errors:
        raise ValueError("\n".join(errors))
    return {
        "status": "passed",
        "maintained_files_checked": len(paths),
        "active_split": active_split,
        "id_hashes_preserved": True,
        "english_cyrillic_check": "passed; raw source content excluded",
        "local_links": "passed",
        "markdown_anchors": "passed",
        "skill_discovery": "canonical symlink verified",
        "reachable_skill_resources": len(list(skill.rglob("*.md"))),
        "frozen_id_hashes": "passed",
        "experiment_categories": "research comparisons only; technical diagnostics excluded",
        "discussion_topics": coverage["api_visible_topics"],
        "discussion_comments": coverage["unique_comments"],
        "discussion_index_and_fetch_metadata": "passed",
        "discussion_source_hashes": "passed",
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
