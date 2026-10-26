from typing import Any

from gemma4_agent.task_curation.contracts import sha_text
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.patches import apply_patch


def lossless_repair_sources(
    payload: dict[str, Any], production_files: dict[str, str]
) -> dict[str, Any]:
    """Represent full reference files by exact base bytes plus their immutable patch."""
    bases = {
        item["path"]: "".join(line for _, line in item["lines"])
        for item in payload["candidate_evidence"].values()
        if item["kind"] == "base" and item["path"] in production_files
    }
    reconstructed = apply_patch(payload["production_patch"], bases)
    if reconstructed != production_files:
        raise TechnicalFailure("reference_reconstruction_mismatch", "Reference source differs")
    result = dict(payload)
    result.pop("original_reference_post_patch_files")
    result["reference_source_encoding"] = {
        "format": "complete_base_plus_exact_production_diff_v1",
        "scope": "Reconstruct every reference production file from the complete base catalog and production_patch. No source truncation. Current test files remain the only editable version.",
        "post_patch_sha256": {name: sha_text(text) for name, text in production_files.items()},
    }
    return result
