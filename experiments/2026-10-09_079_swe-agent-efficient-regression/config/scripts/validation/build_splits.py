#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

VERSION = "cv_v1_grouped_temporal_60_20_20_v1"


class SplitMetadata(TypedDict):
    instance_id: str
    repo: str
    base_commit: str
    created_at: str


class PoolCounts(TypedDict):
    n: int
    by_repo: dict[str, int]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_metadata(path: Path) -> tuple[list[SplitMetadata], str]:
    raw = path.read_bytes()
    rows: list[SplitMetadata] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        # Only these fields can influence assignment; labels/text are never used.
        row = SplitMetadata(
            instance_id=record["instance_id"],
            repo=record["repo"],
            base_commit=record["base_commit"],
            created_at=record["created_at"],
        )
        if not all(isinstance(v, str) and v for v in row.values()):
            raise ValueError("Missing/non-string split metadata")
        datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
        rows.append(row)
    if len({r["instance_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate instance_id")
    if not rows:
        raise ValueError("Empty dataset")
    return rows, sha(raw)


def make_plan(
    rows: Sequence[SplitMetadata],
    seed: int = 42,
) -> tuple[dict[str, list[str]], dict[str, PoolCounts], list[str]]:
    repos: defaultdict[str, list[SplitMetadata]] = defaultdict(list)
    for row in rows:
        repos[row["repo"]].append(row)
    partitions = {name: [] for name in ("dev", "selection", "final_holdout")}
    diagnostic_repos = []
    for repo, repo_rows in sorted(repos.items()):
        groups: defaultdict[str, list[SplitMetadata]] = defaultdict(list)
        for row in repo_rows:
            groups[row["base_commit"]].append(row)
        ordered = sorted(
            groups.values(),
            key=lambda g: (
                max(datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) for r in g),
                g[0]["base_commit"],
            ),
        )
        if len(repo_rows) < 5:
            diagnostic_repos.append(repo)
        else:
            quota = math.ceil(len(repo_rows) * 0.2)
            for role in ("final_holdout", "selection"):
                picked = 0
                while picked < quota:
                    if len(ordered) <= 1:
                        raise ValueError(f"Too few independent groups for {repo}")
                    group = ordered.pop()
                    partitions[role].extend(r["instance_id"] for r in group)
                    picked += len(group)
        partitions["dev"].extend(r["instance_id"] for g in ordered for r in g)
    partitions = {k: sorted(v) for k, v in partitions.items()}
    assigned = {iid: role for role, ids in partitions.items() for iid in ids}
    if len(assigned) != len(rows) or sum(map(len, partitions.values())) != len(rows):
        raise ValueError("Partitions are not a disjoint exhaustive cover")
    group_roles = defaultdict(set)
    for row in rows:
        group_roles[(row["repo"], row["base_commit"])].add(assigned[row["instance_id"]])
    if any(len(roles) != 1 for roles in group_roles.values()):
        raise ValueError("Base-commit group crosses partitions")
    rng = random.Random(seed)
    smoke = []
    dev = set(partitions["dev"])
    for _repo, repo_rows in sorted(repos.items()):
        ids = sorted(r["instance_id"] for r in repo_rows if r["instance_id"] in dev)
        smoke.extend(rng.sample(ids, min(4, len(ids))))
    partitions["smoke"] = sorted(smoke)
    by_id = {r["instance_id"]: r for r in rows}
    counts: dict[str, PoolCounts] = {
        role: {
            "n": len(ids),
            "by_repo": dict(sorted(Counter(by_id[i]["repo"] for i in ids).items())),
        }
        for role, ids in partitions.items()
    }
    return partitions, counts, diagnostic_repos


def freeze(source: Path, out: Path, check: bool = False) -> dict[str, Any]:
    rows, dataset_hash = load_metadata(source)
    partitions, counts, diagnostics = make_plan(rows)
    files = {
        f"{role}_ids.txt": ("\n".join(ids) + "\n").encode() for role, ids in partitions.items()
    }
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        expected = {
            "split_id": "cv_v1",
            "frozen": True,
            "generator": VERSION,
            "dataset_sha256": dataset_hash,
            "group_key": ["repo", "base_commit"],
            "smoke_seed": 42,
            "counts": counts,
            "diagnostic_only_repos": diagnostics,
            "files_sha256": {k: sha(v) for k, v in files.items()},
        }
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Frozen manifest mismatch; create a new split version")
        for name, data in files.items():
            if (out / name).read_bytes() != data:
                raise ValueError(f"Frozen split modified: {name}")
        return {"status": "checked", "split_id": "cv_v1", "counts": counts}
    if check:
        raise ValueError("No frozen manifest")
    # Never overwrite orphaned ID files either.
    if any((out / name).exists() for name in files):
        raise ValueError("Existing ID files without manifest; inspect before freezing")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    manifest = {
        "split_id": "cv_v1",
        "generator": VERSION,
        "frozen": True,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset_path": "data/tasks.jsonl",
        "dataset_sha256": dataset_hash,
        "group_key": ["repo", "base_commit"],
        "ordering": "group max created_at ascending; base_commit tie-break",
        "fractions_target": {"dev": 0.6, "selection": 0.2, "final_holdout": 0.2},
        "allocation": "latest whole groups until ceil(0.2*n) final, then selection; remainder dev",
        "smoke_seed": 42,
        "smoke_rule": "up to four dev instances per repo",
        "diagnostic_only_repos": diagnostics,
        "counts": counts,
        "files_sha256": {k: sha(v) for k, v in files.items()},
        "label_or_problem_text_used_for_assignment": False,
        "external_repo_disjoint_validation": "not_built",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {"status": "frozen", "split_id": "cv_v1", "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or check frozen cv_v1 task assignments.")
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("experiments/_splits/cv_v1"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze(args.tasks, args.out, args.check), indent=2))


if __name__ == "__main__":
    main()
