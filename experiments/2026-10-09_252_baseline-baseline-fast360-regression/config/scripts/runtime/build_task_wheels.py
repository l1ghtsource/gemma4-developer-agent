import argparse
import hashlib
import json
import os
import tarfile
import tomllib
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

from scripts import ROOT
from scripts.runtime.runtime_tools import sha256, verify_manifest
from scripts.validation.gold_health import health_ids


def metadata_pins(
    pyproject: str,
    poetry_lock: str,
    versions: dict[str, list[str]],
    test_requirements: str = "",
) -> dict[str, str]:
    """Use declared constraints and historical test dependencies, never test results."""
    project = tomllib.loads(pyproject)
    pins = {}
    for raw in project.get("project", {}).get("dependencies", []):
        requirement = Requirement(raw)
        name = canonicalize_name(requirement.name)
        if name == "starlette":
            candidates = [v for v in versions.get(name, []) if v in requirement.specifier]
            if not candidates:
                raise ValueError(f"No available wheel satisfies base requirement: {raw}")
            from packaging.version import Version

            pins[name] = max(candidates, key=Version)
    if poetry_lock:
        for package in tomllib.loads(poetry_lock).get("package", []):
            name = canonicalize_name(package["name"])
            if name in {"pygments", "attrs"}:
                pins[name] = package["version"]
    for raw in test_requirements.splitlines():
        raw = raw.split("#", 1)[0].strip()
        if not raw or raw.startswith("-"):
            continue
        requirement = Requirement(raw)
        name = canonicalize_name(requirement.name)
        if name in {"dirty-equals", "pytest-httpbin"}:
            exact = [s.version for s in requirement.specifier if s.operator == "=="]
            if len(exact) == 1 and "*" not in exact[0]:
                pins[name] = exact[0]
    return pins


def base_metadata(snapshot: Path) -> tuple[str, str, str]:
    contents = {}
    with tarfile.open(snapshot) as archive:
        for member in archive.getmembers():
            name = member.name.removeprefix("./")
            if (
                name
                in (
                    "pyproject.toml",
                    "poetry.lock",
                    "requirements-tests.txt",
                    "requirements-dev.txt",
                )
                and member.isfile()
            ):
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unreadable base metadata: {snapshot}/{name}")
                contents[name] = stream.read().decode()
    return (
        contents.get("pyproject.toml", ""),
        contents.get("poetry.lock", ""),
        "\n".join(
            contents.get(name, "") for name in ("requirements-tests.txt", "requirements-dev.txt")
        ),
    )


def wheel_catalog(directories: list[Path]) -> dict[str, dict[str, Path]]:
    catalog: dict[str, dict[str, Path]] = {}
    for directory in directories:
        for path in sorted(directory.glob("*.whl")):
            name, version, _, _ = parse_wheel_filename(path.name)
            catalog.setdefault(name, {})[str(version)] = path
    return catalog


def build(
    root: Path = ROOT,
    *,
    output: Path | None = None,
    inventory_only: bool = False,
    scope: str = "dev",
) -> dict[str, Any]:
    ids = health_ids(
        "gold_all" if scope == "all" else "dev", [], root, allow_heldout_health=scope == "all"
    )
    original = root / "data/wheels"
    extra = root / "third_party/compat-wheelhouse"
    if extra.exists() and not inventory_only:
        verify_manifest(extra)
    catalog = wheel_catalog([original, extra])
    versions = {name: list(entries) for name, entries in catalog.items()}
    profile = output or root / "third_party" / (
        "task-wheel-profiles-all-v1" if scope == "all" else "task-wheel-profiles-v2"
    )
    tasks: dict[str, dict[str, Any]] = {}
    needed = set()
    for iid in ids:
        snapshot = root / "data/snapshots" / f"{iid}.tgz"
        project, lock, requirements = base_metadata(snapshot)
        pins = metadata_pins(project, lock, versions, requirements)
        needed.update(
            (name, version)
            for name, version in pins.items()
            if version not in catalog.get(name, {})
        )
        tasks[iid] = {
            "pins": pins,
            "base_snapshot_sha256": sha256(snapshot),
            "pyproject_sha256": hashlib.sha256(project.encode()).hexdigest(),
            "poetry_lock_sha256": hashlib.sha256(lock.encode()).hexdigest() if lock else None,
            "test_requirements_sha256": hashlib.sha256(requirements.encode()).hexdigest(),
        }
    if inventory_only:
        return {"tasks": tasks, "missing_wheels": sorted(needed)}
    if needed:
        raise ValueError(f"Missing wheels declared by base repository locks: {sorted(needed)}")
    if (profile / "manifest.json").exists():
        prior = json.loads((profile / "manifest.json").read_text())
        if prior["dataset_sha256"] != sha256(root / "data/tasks.jsonl") or set(
            prior["tasks"]
        ) != set(tasks):
            raise ValueError(
                "Existing wheel profiles have different frozen inputs; choose a new output"
            )
        for iid, task in tasks.items():
            if any(prior["tasks"][iid].get(key) != value for key, value in task.items()):
                raise ValueError(f"Existing wheel profile metadata changed: {iid}")
        return {
            "profiles": len(tasks),
            "manifest_sha256": sha256(profile / "manifest.json"),
            "status": "matching manifest reused; execution rechecks wheel bytes",
        }
    profile.mkdir(parents=True)
    for iid, task in tasks.items():
        directory = profile / iid
        directory.mkdir()
        selected = [
            p
            for p in original.glob("*.whl")
            if canonicalize_name(parse_wheel_filename(p.name)[0]) not in task["pins"]
        ]
        selected += [catalog[name][version] for name, version in task["pins"].items()]
        for path in selected:
            os.link(path, directory / path.name)
        task["wheel_hashes"] = {p.name: sha256(p) for p in sorted(selected)}
    manifest = {
        "schema_version": "base_metadata_wheels_v1",
        "split_id": "cv_v1",
        "scope": scope,
        "dataset_sha256": sha256(root / "data/tasks.jsonl"),
        "selection_rule": "Base Starlette range; Poetry-locked Pygments/attrs; exact base dirty-equals/pytest-httpbin requirements; other supplied wheels unchanged",
        "uses_gold_or_test_patch": False,
        "tasks": tasks,
    }
    (profile / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"profiles": len(tasks), "manifest_sha256": sha256(profile / "manifest.json")}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build task wheel profiles from base repository metadata, never test labels."
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--scope", choices=("dev", "all"), default="dev")
    args = parser.parse_args()
    print(
        json.dumps(
            build(output=args.output, inventory_only=args.inventory_only, scope=args.scope),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
