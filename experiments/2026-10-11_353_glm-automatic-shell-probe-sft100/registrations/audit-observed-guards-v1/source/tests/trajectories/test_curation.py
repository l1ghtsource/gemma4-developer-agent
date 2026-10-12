import json
from pathlib import Path

import pytest

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.curation import curate_export


@pytest.fixture
def collection(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / "collection"
    reviews = tmp_path / "reviews"
    experiment = tmp_path / "experiment"
    output = tmp_path / "approved"
    root.mkdir()
    reviews.mkdir()
    write_json(experiment / "run.json", {"cohort_root": str(root)})
    tasks = [{"instance_id": iid} for iid in ["good", "held", "rejected"]]
    (root / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    write_json(root / "config.json", {"tasks": 3})
    write_json(
        root / "manifest.json",
        {
            "tasks_sha256": digest(root / "tasks.jsonl"),
            "config_sha256": digest(root / "config.json"),
        },
    )
    records = []
    for iid in ["good", "held"]:
        directory = root / "artifacts" / iid / "teacher-0/compressed-0"
        record = {
            "instance_id": iid,
            "teacher_attempt": 0,
            "compression_attempt": 0,
            "cohort_sha256": digest(root / "manifest.json"),
        }
        write_json(directory / "sft.json", record)
        (directory / "tools.jsonl").write_text("real observations\n")
        (directory / "patch.diff").write_text("actual patch\n")
        write_json(directory / "evidence-plan.json", {"retained": [0, 1]})
        write_json(
            root / "artifacts" / iid / "result.json",
            {"instance_id": iid, "accepted": True, "sft": str(directory / "sft.json")},
        )
        review = {
            "schema": "manual_causal_trace_review_v1",
            "instance_id": iid,
            "teacher_attempt": 0,
            "compression_attempt": 0,
            "automatic_acceptance": True,
            "manual_decision": "hold" if iid == "held" else "approve_pending_complete_audit",
            "semantic_review_passed": iid == "good",
            "approved_for_training": False,
            "review_scope": "All actions and observations",
            "findings": [{"kind": "future_result_claim"}] if iid == "held" else [],
        }
        for name, field in [
            ("sft.json", "source_record_sha256"),
            ("tools.jsonl", "source_tools_sha256"),
            ("evidence-plan.json", "source_evidence_plan_sha256"),
            ("patch.diff", "source_patch_sha256"),
        ]:
            review[field] = digest(directory / name)
        write_json(reviews / f"{iid}.json", review)
        records.append(record)
    write_json(
        root / "artifacts/rejected/result.json", {"instance_id": "rejected", "accepted": False}
    )
    (root / "sft-audited.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    write_json(
        root / "sft-audit.json",
        {
            "complete": True,
            "planned": 3,
            "completed": 3,
            "accepted": 2,
            "sft_sha256": digest(root / "sft-audited.jsonl"),
            "provider_cost": {
                "complete_cost": False,
                "unknown_interrupted_requests": ["request-x"],
            },
        },
    )
    return root, reviews, output, experiment


def test_only_reviewed_audited_records_export_without_changing_originals(
    collection: tuple[Path, Path, Path, Path],
) -> None:
    root, reviews, output, experiment = collection
    before = {p: digest(p) for p in [*root.rglob("*"), *reviews.rglob("*")] if p.is_file()}
    result = curate_export(root, reviews, output, experiment)
    assert result["planned"] == result["completed"] == 3
    assert result["automatic_accepted"] == result["independent_audit_accepted"] == 2
    assert result["manually_reviewed"] == 2
    assert result["manually_approved"] == 1
    assert result["approved_yield_all_planned"] == 1 / 3
    assert result["provider_cost"]["complete_cost"] is False
    assert [
        r["instance_id"]
        for r in map(json.loads, (output / "sft-manual-approved.jsonl").read_text().splitlines())
    ] == ["good"]
    assert all(digest(path) == expected for path, expected in before.items())
    with pytest.raises(ValueError, match="Preserve prior"):
        curate_export(root, reviews, output, experiment)


@pytest.mark.parametrize(
    "artifact", ["sft.json", "tools.jsonl", "evidence-plan.json", "patch.diff"]
)
def test_changed_inspected_bytes_cannot_inherit_manual_approval(
    collection: tuple[Path, Path, Path, Path], artifact: str
) -> None:
    root, reviews, output, experiment = collection
    path = root / "artifacts/good/teacher-0/compressed-0" / artifact
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="Manually inspected artifact changed"):
        curate_export(root, reviews, output, experiment)
    assert not output.exists()


@pytest.mark.parametrize(
    "reason", ["incomplete", "missing_review", "not_audited", "false_semantic"]
)
def test_incomplete_or_unqualified_collection_does_not_export(
    collection: tuple[Path, Path, Path, Path], reason: str
) -> None:
    root, reviews, output, experiment = collection
    audit = json.loads((root / "sft-audit.json").read_text())
    if reason == "incomplete":
        audit["complete"] = False
    elif reason == "missing_review":
        (reviews / "held.json").unlink()
    elif reason == "not_audited":
        (root / "sft-audited.jsonl").write_text("")
        audit.update(accepted=0, sft_sha256=digest(root / "sft-audited.jsonl"))
    else:
        path = reviews / "good.json"
        value = json.loads(path.read_text())
        value["semantic_review_passed"] = False
        write_json(path, value)
    write_json(root / "sft-audit.json", audit)
    expected = {
        "incomplete": "complete independent audit",
        "missing_review": "Missing human review",
        "not_audited": "No manually approved",
        "false_semantic": "Semantic approval requires",
    }
    with pytest.raises(ValueError, match=expected[reason]):
        curate_export(root, reviews, output, experiment)
    assert not output.exists()
