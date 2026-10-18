import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_external(root: Path, data: Path, *, check: bool = False) -> dict[str, Any]:
    """Freeze the requested external317 development pool without resampling old folds."""
    tasks = data / "tasks.jsonl"
    rows = [json.loads(line) for line in tasks.read_text().splitlines() if line.strip()]
    ids = [row["instance_id"] for row in rows]
    if len(ids) != 317 or len(set(ids)) != 317:
        raise ValueError("cv_v2 requires the exact 317 unique external tasks")
    old = [json.loads(line) for line in (root / "data/tasks.jsonl").read_text().splitlines()]
    overlap = set(ids) & {row["instance_id"] for row in old}
    if overlap:
        raise ValueError("External pool overlaps protected cv_v1 task identities")
    bindings = {}
    for iid in ids:
        bindings[iid] = {
            "snapshot_sha256": digest(data / "snapshots" / f"{iid}.tgz"),
            "lock_sha256": digest(data / "locks" / f"{iid}.txt"),
        }
    metadata = [
        {key: row[key] for key in ("instance_id", "repo", "base_commit", "created_at")}
        for row in rows
    ]
    expected = {
        "split_id": "cv_v2",
        "frozen": True,
        "eval_protocol": "external_dev",
        "dataset_path": "data/external317/tasks.jsonl",
        "dataset_sha256": digest(tasks),
        "counts": {"external_dev": {"n": 317, "by_repo": dict(Counter(r["repo"] for r in rows))}},
        "task_bindings": bindings,
        "metadata": metadata,
        "cv_v1_id_overlap": [],
        "cv_v1_repo_overlap": sorted(
            {r["repo"].lower() for r in rows} & {r["repo"].lower() for r in old}
        ),
        "feedback_access": "All 317 development tasks; adaptive feedback permitted; no blind claim",
        "source": "a_akifev/gemma4-agent/ext/tasks_hidden_like.jsonl",
        "source_selection": "Existing gold-resolved/empty-patch-unresolved subset, async share <=5%, no async gold change, <=3 tasks/repository; inherited selection, no reselection",
        "health_status": "Inherited coarse gold/null screening; independent strict JUnit health unverified",
    }
    out = root / "experiments/_splits/cv_v2"
    ids_bytes = ("\n".join(ids) + "\n").encode()
    expected["files_sha256"] = {"external_dev_ids.txt": hashlib.sha256(ids_bytes).hexdigest()}
    path = out / "manifest.json"
    if path.exists():
        actual = json.loads(path.read_text())
        if any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError("Frozen cv_v2 inputs changed")
        if (out / "external_dev_ids.txt").read_bytes() != ids_bytes:
            raise ValueError("Frozen external IDs changed")
    elif check:
        raise ValueError("cv_v2 has not been frozen")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "external_dev_ids.txt").write_bytes(ids_bytes)
        path.write_text(
            json.dumps(expected | {"created_at_utc": datetime.now(UTC).isoformat()}, indent=2)
            + "\n"
        )
    return {
        "split_id": "cv_v2",
        "n_tasks": 317,
        "n_repos": len(expected["counts"]["external_dev"]["by_repo"]),
        "dataset_sha256": expected["dataset_sha256"],
    }
