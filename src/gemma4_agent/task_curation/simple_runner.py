from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.task_curation import requests
from gemma4_agent.task_curation.bounded_repairs import BoundedLineRepair, audit_bounded_repair
from gemma4_agent.task_curation.contracts import identity, parse_object, save, sha_file, sha_text
from gemma4_agent.task_curation.costs import saved_cost
from gemma4_agent.task_curation.failures import TechnicalFailure, failure_record
from gemma4_agent.task_curation.logical_repairs import derive_logical_repair
from gemma4_agent.task_curation.patches import apply_patch, patch_files, read_bases
from gemma4_agent.task_curation.protocol import Protocol, completion_budget
from gemma4_agent.task_curation.simple_review import SimpleReview, simple_messages
from gemma4_agent.task_curation.static_repairs import audit_python_repair
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.teacher_protocol import teacher_request_tokens

PROFILE = "simple_review_v1"


def preflight(
    config: CollectionConfig, message: list[dict[str, str]], kind: str, protocol: Protocol = PROFILE
) -> None:
    body = requests.request_body(config, message, kind, protocol)
    count = teacher_request_tokens(
        config, requests.tokenizer_for(str(config.teacher_tokenizer)), body
    )
    completion_budget(count, config.planner_output_tokens, config.teacher_context_tokens, protocol)


def repaired_candidate(
    candidate: dict[str, Any],
    files: dict[str, str],
    bases: dict[str, str],
    repair: BoundedLineRepair,
    directory: Path,
    version: int,
) -> tuple[dict[str, Any], dict[str, str]]:
    bounds = audit_bounded_repair(repair, files)
    save(directory / f"repair-bounds-{version}.json", bounds)
    issue, patch, edits = derive_logical_repair(
        candidate["problem_statement"], candidate["test_patch"], bases, repair.logical_repair()
    )
    updated = apply_patch(patch, bases)
    report = audit_python_repair(files, updated)
    save(directory / f"repair-static-{version}.json", report)
    if not report["passed"]:
        raise TechnicalFailure(
            "repair_unresolved_global",
            "Derived tests introduce unresolved names",
            report_sha256=identity(report),
        )
    after = {**candidate, "problem_statement": issue, "test_patch": patch}
    save(
        directory / f"changes-{version}.json",
        {
            "before_sha256": identity(candidate),
            "after_sha256": identity(after),
            "test_edits": edits,
            "explanation": repair.explanation,
            "bounded_repair_audit_sha256": identity(bounds),
            "static_repair_audit_sha256": identity(report),
        },
    )
    return after, updated


async def curate_simple(
    entry: dict[str, Any],
    directory: Path,
    config: CollectionConfig,
    policies: dict[str, str],
    repair_rounds: int,
    protocol: Protocol = PROFILE,
) -> dict[str, Any]:
    """Two source reviews, bounded repair, then fresh reviews; no task execution or retry."""
    if not 0 <= repair_rounds <= 2:
        raise ValueError("At most two repair rounds")
    directory.mkdir(exist_ok=False)
    original = entry["task"]
    candidate = dict(original)
    versions: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "task_id": entry["task_id"],
        "protocol": protocol,
        "original_row_sha256": identity(original),
        "provenance": entry["provenance"],
        "duplicate_component": entry.get("duplicate_component"),
        "aliases": entry.get("aliases", []),
        "original_transition_labels": {
            k: original.get(k) for k in ["FAIL_TO_PASS", "PASS_TO_PASS"]
        },
        "repaired": False,
        "issue_repaired": False,
        "tests_repaired": False,
        "judge_passed": False,
        "status": "pending",
        "native_revalidated": False,
        "training_qualified": False,
        "versions": versions,
        "started_at_utc": datetime.now(UTC).isoformat(),
    }
    stage = "source_preflight"
    try:
        snapshot = Path(entry["snapshot"])
        if sha_file(snapshot) != entry["snapshot_sha256"]:
            raise ValueError("Frozen snapshot changed")
        bases = read_bases(snapshot, patch_files(original["test_patch"]))
        files = apply_patch(original["test_patch"], bases)
        metadata = (
            read_bases(
                snapshot,
                [
                    "pyproject.toml",
                    "setup.cfg",
                    "setup.py",
                    "requirements.txt",
                    "pytest.ini",
                    "tox.ini",
                ],
            )
            if protocol == "practical_review_v1"
            else None
        )
        if metadata is not None:
            save(
                directory / "project-metadata.json",
                {
                    "files": metadata,
                    "sha256": {p: sha_text(t) for p, t in metadata.items()},
                    "source_executed": False,
                },
            )
        production_bases = read_bases(snapshot, patch_files(original["patch"]))
        apply_patch(original["patch"], production_bases)
        for version in range(repair_rounds + 1):
            save(directory / f"candidate-{version}.json", candidate)
            messages = {
                kind: simple_messages(
                    kind,
                    original,
                    candidate,
                    policies[kind],
                    test_files=files,
                    base_test_files=bases,
                    base_production_files=production_bases,
                    project_metadata=metadata,
                )
                for kind in ("test_review", "reference_review")
            }
            # Check both complete inputs before spending the first model call.
            for kind, message in messages.items():
                stage = f"{kind}-preflight-{version}"
                preflight(config, message, kind, protocol)
            reviews = {}
            hashes = {}
            for kind, message in messages.items():
                stage = f"{kind}-{version}"
                answer = await requests.call(
                    config, directory / stage, message, kind, protocol=protocol
                )
                reviews[kind] = SimpleReview.model_validate(parse_object(answer)).model_dump()
                hashes[kind] = sha_text(answer)
            versions.append(
                {
                    "candidate_sha256": identity(candidate),
                    "reviews": reviews,
                    "answer_hashes": hashes,
                }
            )
            if any(review["missing_context"] for review in reviews.values()):
                result["status"] = "issue_context_insufficient"
                break
            if not any(review["problems"] for review in reviews.values()):
                final = dict(candidate)
                if result["tests_repaired"]:
                    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                        final.pop(key, None)
                result.update(
                    judge_passed=True,
                    final_task=final,
                    status="accepted_repaired" if result["repaired"] else "accepted_original",
                )
                break
            if version == repair_rounds:
                result["status"] = "semantic_rejected"
                break
            stage = f"repair-{version + 1}"
            message = simple_messages(
                "repair",
                original,
                candidate,
                policies["repair"],
                test_files=files,
                base_test_files=bases,
                base_production_files=production_bases,
                project_metadata=metadata,
                reviews=reviews,
            )
            answer = await requests.call(
                config, directory / stage, message, "repair", protocol=protocol
            )
            repair = BoundedLineRepair.model_validate(parse_object(answer))
            save(directory / f"repair-proposal-{version + 1}.json", repair.model_dump())
            if not repair.possible:
                result["status"] = "repair_not_possible"
                break
            updated, updated_files = repaired_candidate(
                candidate, files, bases, repair, directory, version + 1
            )
            if updated == candidate:
                result["status"] = "repair_no_change"
                break
            candidate, files = updated, updated_files
            result.update(
                repaired=True,
                issue_repaired=candidate["problem_statement"] != original["problem_statement"],
                tests_repaired=candidate["test_patch"] != original["test_patch"],
            )
    except Exception as exc:
        result.update(
            status="technical_failure",
            error=f"{type(exc).__name__}: {exc}",
            technical_failure=failure_record(exc, stage),
        )
    result.update(
        cost=saved_cost(directory),
        finished_at_utc=datetime.now(UTC).isoformat(),
        execution_revalidation_required=result["tests_repaired"],
        native_status="not_run_for_this_corpus_version",
    )
    save(directory / "result.json", result)
    return result
