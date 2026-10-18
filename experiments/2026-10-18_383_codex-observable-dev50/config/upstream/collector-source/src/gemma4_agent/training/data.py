import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import digest, write_json


def validate_encoding(row: dict[str, Any], max_length: int) -> dict[str, Any]:
    encoding = row["encoding"]
    ids, labels, mask = (encoding[key] for key in ("input_ids", "labels", "loss_mask"))
    if not ids or len(ids) != len(labels) or len(ids) != len(mask):
        raise ValueError("Inconsistent token/mask lengths")
    if len(ids) > max_length:
        raise ValueError("Training cannot silently truncate a trajectory")
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Invalid token ID")
    if any(
        m not in (0, 1) or label != (token if m else -100)
        for token, label, m in zip(ids, labels, mask, strict=True)
    ):
        raise ValueError("Target labels differ from the audited mask")
    if labels[0] != -100 or not any(label != -100 for label in labels[1:]):
        raise ValueError("No shifted causal targets or unmasked initial token")
    if not row["budget"]["passed"]:
        raise ValueError("Source trajectory failed its student budget")
    return {"input_ids": ids, "labels": labels}


def prepare_training_data(
    audited: Path, audit: Path, cv_manifest: Path, output: Path, max_length: int = 32768
) -> dict[str, Any]:
    report = json.loads(audit.read_text())
    if digest(audited) != report["sft_sha256"]:
        raise ValueError("Independent audit does not bind these dataset bytes")
    cv = json.loads(cv_manifest.read_text())
    forbidden_ids = set(cv["task_bindings"])
    metadata = cv["metadata"]
    if {row["instance_id"] for row in metadata} != forbidden_ids:
        raise ValueError("Evaluation identity bindings and metadata disagree")
    forbidden_repos = {binding["repo"].lower() for binding in metadata}
    forbidden_owners = {repo.split("/")[0] for repo in forbidden_repos}
    rows, provenance, identities = [], [], set()
    for line in audited.read_text().splitlines():
        record = json.loads(line)
        iid, repo = record["instance_id"], record["repo"].lower()
        if iid in identities:
            raise ValueError("Duplicate training task identity")
        identities.add(iid)
        if (
            iid in forbidden_ids
            or repo in forbidden_repos
            or repo.split("/")[0] in forbidden_owners
        ):
            raise ValueError("Training task intersects an external317 owner family: " + iid)
        rows.append(validate_encoding(record, max_length))
        provenance.append(
            {
                "instance_id": iid,
                "repo": repo,
                "base_commit": record["base_commit"],
                "patch_sha256": record["patch_sha256"],
                "sequence_tokens": len(rows[-1]["input_ids"]),
                "target_tokens": sum(token != -100 for token in rows[-1]["labels"]),
            }
        )
    if not rows or len(rows) != report["accepted"]:
        raise ValueError("Audit count and nonempty training export disagree")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(output / "lineage.json", provenance)
    result = {
        "schema": "audited_action_sft_training_data_v1",
        "source": str(audited),
        "source_sha256": digest(audited),
        "audit_sha256": digest(audit),
        "cv_manifest_sha256": digest(cv_manifest),
        "data_sha256": digest(path),
        "lineage_sha256": digest(output / "lineage.json"),
        "examples": len(rows),
        "source_planned": report["planned"],
        "source_completed": report["completed"],
        "source_complete": report["complete"],
        "tokens": sum(item["sequence_tokens"] for item in provenance),
        "target_tokens": sum(item["target_tokens"] for item in provenance),
        "max_sequence_tokens": max(item["sequence_tokens"] for item in provenance),
        "min_sequence_tokens": min(item["sequence_tokens"] for item in provenance),
        "eval_id_repo_owner_overlap": 0,
        "silent_truncation": False,
        "packing": False,
        "reasoning_targets": False,
        "quality_scope": "Old automatic action-SFT baseline; no semantic or student superiority claim",
    }
    write_json(output / "manifest.json", result)
    return result
