from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.task_curation.bounded_repairs import BoundedLineRepair
from gemma4_agent.task_curation.contracts import identity, save
from gemma4_agent.task_curation.costs import saved_cost
from gemma4_agent.task_curation.failures import failure_record
from gemma4_agent.task_curation.patches import apply_patch, patch_files, read_bases
from gemma4_agent.task_curation.repository import RepositoryView, Snapshot, test_path
from gemma4_agent.task_curation.repository_patch import production_overlay
from gemma4_agent.task_curation.repository_session import (
    RepositoryLimits,
    ReviewBudgetExhausted,
    run_session,
)
from gemma4_agent.task_curation.simple_runner import repaired_candidate
from gemma4_agent.trajectories.contracts import CollectionConfig


async def curate_repository(
    entry: dict[str, Any],
    directory: Path,
    config: CollectionConfig,
    policies: dict[str, str],
    repair_rounds: int,
    limits: RepositoryLimits | None,
    protocol: Literal[
        "repository_review_v1", "repository_review_v2", "repository_review_v3"
    ] = "repository_review_v1",
) -> dict[str, Any]:
    if not 0 <= repair_rounds <= 2:
        raise ValueError("At most two repair rounds")
    direct = protocol in ("repository_review_v2", "repository_review_v3")
    single_review = protocol == "repository_review_v3"
    if direct and (limits is not None or repair_rounds > 1):
        raise ValueError("Direct review uses no turn/tool caps and at most one repair attempt")
    if not direct and limits is None:
        raise ValueError("Historical repository review requires explicit limits")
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
            k: original.get(k) for k in ("FAIL_TO_PASS", "PASS_TO_PASS")
        },
        "repaired": False,
        "issue_repaired": False,
        "tests_repaired": False,
        "judge_passed": False,
        "native_revalidated": False,
        "training_qualified": False,
        "versions": versions,
        "repository_limits": limits.model_dump() if limits is not None else None,
        "started_at_utc": datetime.now(UTC).isoformat(),
    }
    if single_review:
        result.update(reference_review_performed=False, reference_consistency_verified=False)
    snapshot = None
    stage = "source_preflight"
    try:
        path = Path(entry["snapshot"])
        snapshot = Snapshot(path, entry["snapshot_sha256"])
        bases = read_bases(path, patch_files(original["test_patch"]))
        files = apply_patch(original["test_patch"], bases)
        if production_overlay(original["test_patch"], snapshot) != files:
            raise ValueError("Test patch requires an unsupported rename or insertion adapter")
        production = production_overlay(original["patch"], snapshot)
        if set(files) & set(production):
            raise ValueError("Production and candidate test paths overlap")
        if any(test_path(p) for p in production):
            raise ValueError("Reference patch contains test paths, which this adapter isolates")
        for version in range(repair_rounds + 1):
            save(directory / f"candidate-{version}.json", candidate)
            reviews = {}
            session_hashes = {}
            version_record = {
                "candidate_sha256": identity(candidate),
                "reviews": reviews,
                "review_hashes": session_hashes,
            }
            if direct:
                # Retain the original assessment even if a later stage cannot finish.
                versions.append(version_record)
            kinds = ("test_review",) if single_review else ("test_review", "reference_review")
            for kind in kinds:
                stage = f"{kind}-{version}"
                reference = kind == "reference_review"
                view = RepositoryView(
                    snapshot,
                    production if reference else dict(files),
                    label="reference-production" if reference else "candidate-tests",
                    hidden=set(files) if reference else set(),
                    hide_tests=reference,
                )
                current_paths = [
                    p
                    for p, text in (production if reference else files).items()
                    if text is not None
                ]
                required = [("current", p) for p in current_paths]
                if reference or direct:
                    required += [("base", p) for p in production if p in snapshot.members]
                if any(not view.visible(p) for _, p in required):
                    raise ValueError("Reference patch touches paths hidden from reference review")
                initial = {
                    "current_issue": candidate["problem_statement"],
                    "changed_paths": current_paths,
                }
                if single_review:
                    initial["original_issue"] = original["problem_statement"]
                if reference:
                    initial["original_issue"] = original["problem_statement"]
                    initial["deleted_paths"] = [p for p, text in production.items() if text is None]
                reviews[kind] = await run_session(
                    config, directory, stage, view, initial, policies[kind], required, limits
                )
                session_hashes[kind] = identity(reviews[kind])
            if not direct:
                versions.append(version_record)
            if any(r["missing_context"] for r in reviews.values()):
                result["status"] = "needs_external_context"
                break
            if not any(r["problems"] for r in reviews.values()):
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
            view = RepositoryView(snapshot, {**production, **files}, label="repair-with-reference")
            proposal = await run_session(
                config,
                directory,
                stage,
                view,
                {
                    "original_issue": original["problem_statement"],
                    "current_issue": candidate["problem_statement"],
                    "current_test_paths": sorted(files),
                    "problems_to_fix": reviews,
                },
                policies["repair"],
                (
                    [("current", p) for p in files]
                    + [("current", p) for p, text in production.items() if text is not None]
                    + [("base", p) for p in production if p in snapshot.members]
                    if direct
                    else []
                ),
                limits,
                repair_files=files,
            )
            repair = BoundedLineRepair.model_validate(proposal)
            save(directory / f"repair-proposal-{version + 1}.json", proposal)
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
    except ReviewBudgetExhausted as exc:
        result.update(
            status="review_budget_exhausted", incomplete_stage=stage, budget_reason=str(exc)
        )
    except Exception as exc:
        result.update(
            status="input_unsupported" if stage == "source_preflight" else "technical_failure",
            error=f"{type(exc).__name__}: {exc}",
            technical_failure=failure_record(exc, stage),
        )
    finally:
        if snapshot is not None:
            snapshot.close()
    result.update(
        cost=saved_cost(directory),
        finished_at_utc=datetime.now(UTC).isoformat(),
        execution_revalidation_required=result["tests_repaired"],
        native_status="not_run_for_this_corpus_version",
    )
    save(directory / "result.json", result)
    return result
