import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from scripts.runtime.runtime_tools import sha256


def write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x") as stream:
            stream.write(json.dumps(value, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)


def tree_hashes(directory: Path, *, allow_internal_symlinks: bool = False) -> dict[str, str]:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            if not allow_internal_symlinks or not path.resolve().is_relative_to(
                directory.resolve()
            ):
                raise ValueError(f"Snapshot cannot contain external or undeclared symlinks: {path}")
            files[str(path.relative_to(directory))] = hashlib.sha256(
                b"symlink\0" + os.fsencode(os.readlink(path))
            ).hexdigest()
            continue
        if path.is_file() and "__pycache__" not in path.parts:
            files[str(path.relative_to(directory))] = sha256(path)
    return files


def tree_digest(directory: Path, *, allow_internal_symlinks: bool = False) -> str:
    return hashlib.sha256(
        json.dumps(
            tree_hashes(directory, allow_internal_symlinks=allow_internal_symlinks), sort_keys=True
        ).encode()
    ).hexdigest()


def stripped_sample(source: Path, target: Path) -> None:
    """Remove only sample adapter declarations and weights from an independent copy."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("adapters", "__pycache__"))
    for path in target.rglob("*.yaml"):
        original = path.read_text()
        path.write_text(re.sub(r"(?m)^[ \t]*adapter: [^\n]+\n", "", original))


def seed_candidate(source: Path, target: Path, seed: int) -> None:
    shutil.copytree(source, target)
    sampling = target / "configs/sampling.yaml"
    text = sampling.read_text()
    if re.search(r"(?m)^seed:", text):
        raise ValueError("Candidate sampling already declares a seed")
    sampling.write_text(text.rstrip() + f"\nseed: {seed}\n")


def frozen_dev_ids(root: Path) -> list[str]:
    split = root / "experiments/_splits/cv_v1"
    manifest = json.loads((split / "manifest.json").read_text())
    if sha256(split / "dev_ids.txt") != manifest["files_sha256"]["dev_ids.txt"]:
        raise ValueError("Frozen development IDs changed")
    if sha256(root / "data/tasks.jsonl") != manifest["dataset_sha256"]:
        raise ValueError("Frozen dataset changed")
    ids = (split / "dev_ids.txt").read_text().splitlines()
    if len(ids) != 75 or len(set(ids)) != 75:
        raise ValueError("Expected all 75 frozen development tasks")
    return ids


def verify_snapshot(run: Path) -> dict[str, Any]:
    plan = json.loads((run / "run.json").read_text())
    for relative, expected in plan["input_hashes"].items():
        path = run / relative
        digest = (
            hashlib.sha256(b"symlink\0" + os.fsencode(os.readlink(path))).hexdigest()
            if path.is_symlink() and plan.get("allow_internal_symlinks", False)
            else sha256(path)
        )
        if not path.resolve().is_relative_to(run.resolve()) or digest != expected:
            raise ValueError(f"Registered input changed: {relative}")
    for relative, expected in plan["candidate_trees"].items():
        if (
            tree_digest(
                run / relative, allow_internal_symlinks=plan.get("allow_internal_symlinks", False)
            )
            != expected
        ):
            raise ValueError(f"Candidate file set changed: {relative}")
    return plan


def observations(
    run: Path, ids: list[str], seeds: list[int], *, key_name: str = "seed"
) -> list[dict[str, Any]]:
    expected = {(iid, seed) for seed in seeds for iid in ids}
    seen = set()
    rows = []
    prefix = "replicate" if key_name == "replicate_id" else "seed"
    for path in sorted((run / "artifacts").glob(f"{prefix}-*/*/observation.json")):
        row = json.loads(path.read_text())
        key = (row["instance_id"], row[key_name])
        if key not in expected or key in seen:
            raise ValueError(f"Duplicate or unplanned observation: {key}")
        seen.add(key)
        rows.append(row)
    order = {key: index for index, key in enumerate((iid, seed) for seed in seeds for iid in ids)}
    return sorted(rows, key=lambda row: order[(row["instance_id"], row[key_name])])


def next_attempt(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "observation.json").exists():
        raise FileExistsError("Completed observations cannot be rerun")
    index = 1
    while (target := directory / f"attempt-{index:04d}").exists():
        index += 1
    target.mkdir()
    return target


def classify_result(result: dict[str, Any]) -> tuple[str, str | None]:
    """Preserve official PASS even when the agent reported an error or no patch."""
    if result.get("resolved"):
        return "pass", None
    error = str(result.get("error_message") or result.get("error") or "").lower()
    if "failed to apply agent patch" in error:
        return "invalid_patch", "submission"
    if "context" in error and ("length" in error or "overflow" in error):
        return "agent_error", "context_overflow"
    if "timed out" in error or "timeout" in error:
        return "timeout", "timeout"
    if any(word in error for word in ("snapshot file not found", "container setup", "docker")):
        return "env_error", "environment"
    if error and result.get("test_exit_code", -1) == -1:
        return "agent_error", "other"
    if not result.get("agent_patch"):
        return "no_patch", "submission"
    return "fail", "verification"
