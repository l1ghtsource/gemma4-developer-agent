import json
from typing import Any

from gemma4_agent.task_curation.bounded_repairs import bounded_repair_schema
from gemma4_agent.task_curation.contracts import StrictRecord


class SimpleReview(StrictRecord):
    problems: list[str]
    missing_context: list[str]


def simple_schema(kind: str, catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if kind == "repair":
        return bounded_repair_schema(catalog)
    if kind not in {"test_review", "reference_review"}:
        raise ValueError("Unknown simple review stage")
    return SimpleReview.model_json_schema()


def simple_messages(
    kind: str,
    original: dict[str, Any],
    candidate: dict[str, Any],
    policy: str,
    *,
    test_files: dict[str, str],
    base_test_files: dict[str, str],
    base_production_files: dict[str, str],
    reviews: dict[str, Any] | None = None,
    project_metadata: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    payload: dict[str, Any] = {"current_issue": candidate["problem_statement"]}
    catalog = {}
    if kind == "test_review":
        payload.update(
            current_test_files=test_files,
            base_test_files=base_test_files,
            base_production_files=base_production_files,
        )
    elif kind == "reference_review":
        payload.update(
            original_issue=original["problem_statement"],
            base_production_files=base_production_files,
            production_patch=original["patch"],
        )
    elif kind == "repair":
        catalog = {
            f"test_{index}": {
                "kind": "test",
                "path": name,
                "lines": list(enumerate(text.splitlines(keepends=True), 1)),
            }
            for index, (name, text) in enumerate(sorted(test_files.items()))
        }
        payload.update(
            original_issue=original["problem_statement"],
            candidate_evidence=catalog,
            base_test_files=base_test_files,
            base_production_files=base_production_files,
            production_patch=original["patch"],
            problems_to_fix=reviews,
        )
    if project_metadata is not None:
        payload["base_project_metadata"] = project_metadata
        payload["source_versions"] = {
            "base": "Repository BEFORE the requested fix. New tests may correctly fail here.",
            "tests": "Candidate verification tests AFTER the proposed test change.",
        }
    payload["output_schema"] = simple_schema(kind, catalog)
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
    ]
