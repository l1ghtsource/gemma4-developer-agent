from pathlib import Path
from typing import Any, Literal

from gemma4_agent.data_pipeline.models import Candidate, Verification, sha256, write_json


def record_review(
    root: Path, task_id: str, decision: Literal["accepted", "quarantine"], note: str
) -> dict[str, Any]:
    directory = (root / "candidates" / task_id).resolve()
    if not directory.is_relative_to((root / "candidates").resolve()) or len(note.strip()) < 30:
        raise ValueError("Review needs a valid task ID and a concrete alignment/leakage assessment")
    candidate = Candidate.model_validate_json((directory / "candidate.json").read_text())
    verification = directory / "verification.json"
    record = Verification.model_validate_json(verification.read_text())
    if candidate.pool != "external_dev" or record.status != "accepted":
        raise ValueError("Quality review accepts only execution-verified development candidates")
    review = {
        "task_id": task_id,
        "decision": decision,
        "note": note,
        "candidate_sha256": sha256(candidate.model_dump_json()),
        "verification_sha256": sha256(verification.read_bytes()),
        "policy": "original_issue_alignment_and_solution_leakage_v1",
    }
    write_json(directory / "quality-review.json", review)
    return review
