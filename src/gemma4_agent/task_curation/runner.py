import asyncio
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.task_curation import requests
from gemma4_agent.task_curation.behavioral_contract import (
    BehavioralContract,
    audit_behavioral_contract,
    behavioral_catalog,
    resolve_behavioral_verdict,
)
from gemma4_agent.task_curation.bounded_repairs import BoundedLineRepair, audit_bounded_repair
from gemma4_agent.task_curation.challenge_coverage import audit_challenges
from gemma4_agent.task_curation.contracts import (
    Repair,
    Verdict,
    audit_verdict,
    identity,
    parse_object,
    read_jsonl,
    save,
    sha_file,
    sha_text,
)
from gemma4_agent.task_curation.costs import saved_cost
from gemma4_agent.task_curation.coverage import audit_coverage
from gemma4_agent.task_curation.evidence import (
    evidence_catalog,
    resolve_scoped_verdict,
    resolve_verdict,
)
from gemma4_agent.task_curation.failures import TechnicalFailure, failure_record
from gemma4_agent.task_curation.issue_contract import IssueContract, audit_issue_contract
from gemma4_agent.task_curation.line_repairs import LineRepair, derive_line_repair
from gemma4_agent.task_curation.logical_repairs import LogicalLineRepair, derive_logical_repair
from gemma4_agent.task_curation.patches import apply_patch, derive_repair, patch_files, read_bases
from gemma4_agent.task_curation.preservation import resolve_preserved_verdict
from gemma4_agent.task_curation.protocol import Protocol, validate_protocol
from gemma4_agent.task_curation.repository_runner import curate_repository
from gemma4_agent.task_curation.repository_session import RepositoryLimits
from gemma4_agent.task_curation.selection_scope import validate_selection_scope
from gemma4_agent.task_curation.simple_runner import curate_simple
from gemma4_agent.task_curation.static_repairs import audit_python_repair
from gemma4_agent.trajectories.contracts import CollectionConfig


def now() -> str:
    return datetime.now(UTC).isoformat()


async def curate_one(
    entry: dict[str, Any],
    directory: Path,
    config: CollectionConfig,
    policies: dict[str, str],
    repair_rounds: int,
    protocol: Protocol = "quoted_thinking_v1",
    repository_limits: RepositoryLimits | None = None,
) -> dict[str, Any]:
    if protocol in ("repository_review_v1", "repository_review_v2", "repository_review_v3"):
        if protocol == "repository_review_v1" and repository_limits is None:
            raise ValueError("Repository sessions require explicit registered budgets")
        return await curate_repository(
            entry, directory, config, policies, repair_rounds, repository_limits, protocol
        )
    if protocol in ("simple_review_v1", "practical_review_v1"):
        return await curate_simple(entry, directory, config, policies, repair_rounds, protocol)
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
        "started_at_utc": now(),
    }
    bases = None
    test_files = None
    snapshot = entry.get("snapshot")
    try:
        if snapshot and Path(snapshot).exists():
            if sha_file(Path(snapshot)) != entry["snapshot_sha256"]:
                raise ValueError("Frozen snapshot changed")
            bases = read_bases(Path(snapshot), patch_files(original["test_patch"]))
            test_files = apply_patch(original["test_patch"], bases)
        else:
            result["test_file_context_unavailable"] = True
    except (ValueError, OSError, UnicodeError, EOFError) as exc:
        result["test_file_context_error"] = f"{type(exc).__name__}: {exc}"
        bases = None
        test_files = None
    production_files = None
    production_bases = None
    if protocol != "quoted_thinking_v1" and snapshot and Path(snapshot).exists():
        try:
            if sha_file(Path(snapshot)) != entry["snapshot_sha256"]:
                raise ValueError("Frozen snapshot changed")
            production_bases = read_bases(Path(snapshot), patch_files(original["patch"]))
            production_files = apply_patch(original["patch"], production_bases)
        except (ValueError, OSError, UnicodeError, EOFError) as exc:
            result["production_file_context_error"] = f"{type(exc).__name__}: {exc}"
    stage = "initialization"
    try:
        issue_contract = None
        proceed = True
        if protocol in (
            "source_contract_v3",
            "scoped_contract_v4",
            "behavioral_contract_v5",
            "source_bound_behavioral_v6",
            "robust_source_v7",
            "compact_repair_v8",
            "preserved_issue_v9",
            "static_repair_v10",
            "bounded_repair_v11",
            "required_coverage_v12",
            "challenge_coverage_v13",
        ):
            stage = "specification"
            answer = await requests.call(
                config,
                directory / stage,
                requests.messages(stage, original, candidate, policies[stage], protocol=protocol),
                stage,
                protocol=protocol,
            )
            if protocol in (
                "behavioral_contract_v5",
                "source_bound_behavioral_v6",
                "robust_source_v7",
                "compact_repair_v8",
                "preserved_issue_v9",
                "static_repair_v10",
                "bounded_repair_v11",
                "required_coverage_v12",
                "challenge_coverage_v13",
            ):
                contract = BehavioralContract.model_validate(parse_object(answer))
                proceed = audit_behavioral_contract(contract, original["problem_statement"])
            else:
                contract = IssueContract.model_validate(parse_object(answer))
                proceed = audit_issue_contract(contract, original["problem_statement"])
            issue_contract = contract.model_dump()
            save(directory / "issue-contract.json", issue_contract)
            result["issue_contract_sha256"] = identity(issue_contract)
            result["issue_contract_source_sha256"] = identity(original["problem_statement"])
            result["issue_contract_sufficient"] = proceed
            if not proceed:
                result["status"] = "issue_context_insufficient"
        for version in range(repair_rounds + 1) if proceed else []:
            save(directory / f"candidate-{version}.json", candidate)
            disclosure_answer = None
            if protocol in (
                "scoped_contract_v4",
                "behavioral_contract_v5",
                "source_bound_behavioral_v6",
                "robust_source_v7",
                "compact_repair_v8",
                "preserved_issue_v9",
                "static_repair_v10",
                "bounded_repair_v11",
                "required_coverage_v12",
                "challenge_coverage_v13",
            ):
                stage = f"disclosure-{version}"
                disclosure_answer = await requests.call(
                    config,
                    directory / stage,
                    requests.messages(
                        "disclosure", original, candidate, policies["disclosure"], protocol=protocol
                    ),
                    "disclosure",
                    protocol=protocol,
                )
            preservation_answer = None
            if protocol in (
                "preserved_issue_v9",
                "static_repair_v10",
                "bounded_repair_v11",
                "required_coverage_v12",
                "challenge_coverage_v13",
            ):
                stage = f"preservation-{version}"
                preservation_answer = await requests.call(
                    config,
                    directory / stage,
                    requests.messages(
                        "preservation",
                        original,
                        candidate,
                        policies["preservation"],
                        issue_contract=issue_contract,
                        protocol=protocol,
                    ),
                    "preservation",
                    protocol=protocol,
                )
            test_answer = None
            if protocol in (
                "behavioral_contract_v5",
                "source_bound_behavioral_v6",
                "robust_source_v7",
                "compact_repair_v8",
                "preserved_issue_v9",
                "static_repair_v10",
                "bounded_repair_v11",
                "required_coverage_v12",
                "challenge_coverage_v13",
            ):
                stage = f"test-alignment-{version}"
                test_answer = await requests.call(
                    config,
                    directory / stage,
                    requests.messages(
                        "test_alignment",
                        original,
                        candidate,
                        policies["test_alignment"],
                        test_files=test_files,
                        production_files=production_files,
                        base_production_files=production_bases,
                        base_test_files=bases,
                        issue_contract=issue_contract,
                        protocol=protocol,
                    ),
                    "test_alignment",
                    protocol=protocol,
                )
            coverage_answer = None
            coverage_review = None
            coverage_passed = True
            if protocol in ("required_coverage_v12", "challenge_coverage_v13"):
                stage = f"test-coverage-{version}"
                coverage_answer = await requests.call(
                    config,
                    directory / stage,
                    requests.messages(
                        "test_coverage",
                        original,
                        candidate,
                        policies["test_coverage"],
                        test_files=test_files,
                        production_files=production_files,
                        base_production_files=production_bases,
                        base_test_files=bases,
                        issue_contract=issue_contract,
                        protocol=protocol,
                    ),
                    "test_coverage",
                    protocol=protocol,
                )
                coverage_review, coverage_passed = (
                    audit_challenges if protocol == "challenge_coverage_v13" else audit_coverage
                )(
                    coverage_answer,
                    behavioral_catalog(
                        candidate, test_files or {}, production_bases or {}, bases or {}
                    ),
                    len((issue_contract or {}).get("requirements", [])),
                )
            stage = f"judge-{version}"
            answer = await requests.call(
                config,
                directory / f"judge-{version}",
                requests.messages(
                    "judge",
                    original,
                    candidate,
                    policies["judge"],
                    test_files=test_files,
                    production_files=production_files,
                    base_production_files=production_bases,
                    base_test_files=bases,
                    issue_contract=issue_contract,
                    protocol=protocol,
                ),
                "judge",
                protocol=protocol,
            )
            findings = None
            preservation_review = None
            preservation_passed = True
            if (
                preservation_answer is not None
                and test_answer is not None
                and disclosure_answer is not None
            ):
                verdict, findings, preservation_review, preservation_passed = (
                    resolve_preserved_verdict(
                        disclosure_answer,
                        test_answer,
                        answer,
                        preservation_answer,
                        behavioral_catalog(
                            candidate, test_files or {}, production_bases or {}, bases or {}
                        ),
                        original["problem_statement"],
                        candidate["problem_statement"],
                        issue_contract or {},
                    )
                )
            elif test_answer is not None and disclosure_answer is not None:
                verdict, findings = resolve_behavioral_verdict(
                    disclosure_answer,
                    test_answer,
                    answer,
                    behavioral_catalog(
                        candidate, test_files or {}, production_bases or {}, bases or {}
                    ),
                    require_alternatives=protocol
                    in (
                        "source_bound_behavioral_v6",
                        "robust_source_v7",
                        "compact_repair_v8",
                        "preserved_issue_v9",
                        "static_repair_v10",
                        "bounded_repair_v11",
                        "required_coverage_v12",
                        "challenge_coverage_v13",
                    ),
                )
            elif disclosure_answer is not None:
                verdict = resolve_scoped_verdict(
                    disclosure_answer, answer, evidence_catalog(candidate, test_files)
                )
            elif protocol != "quoted_thinking_v1":
                verdict = resolve_verdict(answer, evidence_catalog(candidate, test_files))
            else:
                verdict = Verdict.model_validate(parse_object(answer))
            passed = audit_verdict(
                verdict, candidate["problem_statement"], candidate["test_patch"], test_files
            )
            passed = passed and preservation_passed and coverage_passed
            versions.append(
                {
                    "version": version,
                    "candidate_sha256": identity(candidate),
                    "verdict": verdict.model_dump(),
                    "passed": passed,
                }
            )
            if disclosure_answer is not None:
                versions[-1]["scoped_provider_answer_sha256"] = {
                    "disclosure": sha_text(disclosure_answer),
                    "alignment": sha_text(answer),
                }
            if test_answer is not None:
                versions[-1]["scoped_provider_answer_sha256"] = {
                    "disclosure": sha_text(disclosure_answer or ""),
                    "test_alignment": sha_text(test_answer),
                    "reference": sha_text(answer),
                }
                versions[-1]["test_requirement_findings"] = findings
            if preservation_answer is not None:
                versions[-1]["scoped_provider_answer_sha256"]["preservation"] = sha_text(
                    preservation_answer
                )
                versions[-1]["preservation_review"] = preservation_review
                versions[-1]["preservation_gate_passed"] = preservation_passed
            if coverage_answer is not None:
                versions[-1]["scoped_provider_answer_sha256"]["test_coverage"] = sha_text(
                    coverage_answer
                )
                versions[-1]["coverage_review"] = coverage_review
                versions[-1]["coverage_gate_passed"] = coverage_passed
            save(directory / f"verdict-{version}.json", versions[-1])
            if passed:
                result.update(
                    judge_passed=True,
                    status="accepted_repaired" if version else "accepted_original",
                )
                result["final_task"] = dict(candidate)
                if result["tests_repaired"]:
                    for key in ["FAIL_TO_PASS", "PASS_TO_PASS"]:
                        result["final_task"].pop(key, None)
                    result["test_transition_rederivation_required"] = True
                save(directory / "final_task.json", result["final_task"])
                result["final_task_sha256"] = identity(result["final_task"])
                break
            if version == repair_rounds:
                result["status"] = "semantic_rejected"
                break
            stage = f"repair-{version + 1}"
            answer = await requests.call(
                config,
                directory / f"repair-{version + 1}",
                requests.messages(
                    "repair",
                    original,
                    candidate,
                    policies["repair"],
                    verdict=verdict.model_dump()
                    | (
                        {
                            "preservation_review": preservation_review,
                            "preservation_gate_passed": preservation_passed,
                        }
                        if preservation_review is not None
                        else {}
                    )
                    | (
                        {
                            "coverage_review": coverage_review,
                            "coverage_gate_passed": coverage_passed,
                        }
                        if coverage_review is not None
                        else {}
                    ),
                    test_files=test_files,
                    production_files=production_files,
                    base_production_files=production_bases,
                    base_test_files=bases,
                    issue_contract=issue_contract,
                    protocol=protocol,
                ),
                "repair",
                protocol=protocol,
            )
            repair = (
                BoundedLineRepair
                if protocol
                in ("bounded_repair_v11", "required_coverage_v12", "challenge_coverage_v13")
                else LogicalLineRepair
                if protocol
                in (
                    "robust_source_v7",
                    "compact_repair_v8",
                    "preserved_issue_v9",
                    "static_repair_v10",
                    "bounded_repair_v11",
                    "required_coverage_v12",
                    "challenge_coverage_v13",
                )
                else LineRepair
                if protocol
                in (
                    "source_contract_v3",
                    "scoped_contract_v4",
                    "behavioral_contract_v5",
                    "source_bound_behavioral_v6",
                    "robust_source_v7",
                    "compact_repair_v8",
                    "preserved_issue_v9",
                    "static_repair_v10",
                    "bounded_repair_v11",
                    "required_coverage_v12",
                    "challenge_coverage_v13",
                )
                else Repair
            ).model_validate(parse_object(answer))
            save(directory / f"repair-proposal-{version + 1}.json", repair.model_dump())
            if not repair.possible:
                result["status"] = "repair_not_possible"
                break
            if repair.test_edits and bases is None:
                raise ValueError("Cannot repair tests without exact frozen base files")
            bounds = None
            if isinstance(repair, BoundedLineRepair):
                bounds = audit_bounded_repair(repair, test_files or {})
                save(directory / f"repair-bounds-{version + 1}.json", bounds)
                repair = repair.logical_repair()
            if isinstance(repair, LogicalLineRepair):
                issue, patch, edits = derive_logical_repair(
                    candidate["problem_statement"], candidate["test_patch"], bases or {}, repair
                )
            elif isinstance(repair, LineRepair):
                issue, patch, edits = derive_line_repair(
                    candidate["problem_statement"], candidate["test_patch"], bases or {}, repair
                )
            else:
                issue, patch, edits = derive_repair(
                    candidate["problem_statement"], candidate["test_patch"], bases or {}, repair
                )
            if issue == candidate["problem_statement"] and patch == candidate["test_patch"]:
                result["status"] = "repair_no_change"
                break
            static_report = None
            if patch != candidate["test_patch"]:
                derived_files = apply_patch(patch, bases or {})
                if protocol in (
                    "static_repair_v10",
                    "bounded_repair_v11",
                    "required_coverage_v12",
                    "challenge_coverage_v13",
                ):
                    static_report = audit_python_repair(test_files or {}, derived_files)
                    save(directory / f"repair-static-{version + 1}.json", static_report)
                    if not static_report["passed"]:
                        raise TechnicalFailure(
                            "repair_unresolved_global",
                            "Derived tests introduce unresolved global references",
                            report_sha256=identity(static_report),
                            files=static_report["files"],
                        )
                test_files = derived_files
            candidate = {**candidate, "problem_statement": issue, "test_patch": patch}
            # Original test IDs/results are provenance, not verified labels for revised tests.
            result.update(
                repaired=True,
                issue_repaired=issue != original["problem_statement"],
                tests_repaired=patch != original["test_patch"],
            )
            save(
                directory / f"changes-{version + 1}.json",
                {
                    "issue_before": versions[-1]["candidate_sha256"],
                    "test_edits": edits,
                    "explanation": repair.explanation,
                    "after_sha256": identity(candidate),
                    **(
                        {"bounded_repair_audit_sha256": identity(bounds)}
                        if bounds is not None
                        else {}
                    ),
                    **(
                        {"static_repair_audit_sha256": identity(static_report)}
                        if static_report is not None
                        else {}
                    ),
                },
            )
        result["execution_revalidation_required"] = result["tests_repaired"]
        result["native_status"] = "not_run_for_this_corpus_version"
    except Exception as exc:
        result.update(
            status="technical_failure",
            error=f"{type(exc).__name__}: {exc}",
            technical_failure=failure_record(exc, stage),
        )
    result["cost"] = saved_cost(directory)
    result["finished_at_utc"] = now()
    save(directory / "result.json", result)
    return result


async def run(registration_path: Path) -> dict[str, Any]:
    registration = json.loads(registration_path.read_text())
    if registration["scope"] != "task_issue_test_curation_v1":
        raise ValueError("Wrong curation scope")
    for name, expected in registration["input_hashes"].items():
        if sha_file(Path(name)) != expected:
            raise ValueError("Frozen input changed: " + name)
    output = Path(registration["output"])
    output.mkdir(exist_ok=False)
    save(
        output / "started.json",
        {"at_utc": now(), "pid": os.getpid(), "registration_sha256": sha_file(registration_path)},
    )
    entries = read_jsonl(Path(registration["candidates"]))
    if [e["task_id"] for e in entries] != registration["task_ids"]:
        raise ValueError("Task order differs from registration")
    if len({e["task_id"] for e in entries}) != len(entries):
        raise ValueError("Duplicate task IDs")
    if not 1 <= registration["workers"] <= 8 or not 0 <= registration["repair_rounds"] <= 2:
        raise ValueError("Unbounded worker or repair policy")
    protocol = validate_protocol(registration.get("protocol", "quoted_thinking_v1"))
    validate_selection_scope(registration, protocol, len(entries))
    config = CollectionConfig.model_validate_json(Path(registration["config"]).read_text())
    allowed_teachers = (
        {"deepseek_vllm", "glm_vllm"}
        if protocol
        in (
            "practical_review_v1",
            "repository_review_v1",
            "repository_review_v2",
            "repository_review_v3",
        )
        else {"deepseek_vllm"}
    )
    if config.teacher_protocol not in allowed_teachers or config.structured_output != "json_schema":
        raise ValueError("Explicit supported local teacher schema mode required")
    policy_kinds = ["judge", "repair"]
    if protocol in (
        "source_contract_v3",
        "scoped_contract_v4",
        "behavioral_contract_v5",
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
        "required_coverage_v12",
        "challenge_coverage_v13",
    ):
        policy_kinds.append("specification")
    if protocol in (
        "scoped_contract_v4",
        "behavioral_contract_v5",
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
        "required_coverage_v12",
        "challenge_coverage_v13",
    ):
        policy_kinds.append("disclosure")
    if protocol in (
        "behavioral_contract_v5",
        "source_bound_behavioral_v6",
        "robust_source_v7",
        "compact_repair_v8",
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
        "required_coverage_v12",
        "challenge_coverage_v13",
    ):
        policy_kinds.append("test_alignment")
    if protocol in (
        "preserved_issue_v9",
        "static_repair_v10",
        "bounded_repair_v11",
        "required_coverage_v12",
        "challenge_coverage_v13",
    ):
        policy_kinds.append("preservation")
    if protocol in ("required_coverage_v12", "challenge_coverage_v13"):
        policy_kinds.append("test_coverage")
    if protocol in (
        "simple_review_v1",
        "practical_review_v1",
        "repository_review_v1",
        "repository_review_v2",
    ):
        policy_kinds = ["test_review", "reference_review", "repair"]
    repository_limits = None
    if protocol == "repository_review_v1":
        repository_limits = RepositoryLimits.model_validate(registration["repository_limits"])
        maximum = (
            len(entries)
            * (2 + 3 * registration["repair_rounds"])
            * repository_limits.max_model_calls
        )
        if registration.get("max_model_requests") != maximum:
            raise ValueError("Registered global call bound differs from repository session budgets")
    if protocol == "repository_review_v3":
        policy_kinds = ["test_review"]
        if registration["repair_rounds"]:
            policy_kinds.append("repair")
    if protocol in ("repository_review_v2", "repository_review_v3") and (
        "repository_limits" not in registration
        or registration["repository_limits"] is not None
        or "max_model_requests" not in registration
        or registration["max_model_requests"] is not None
        or registration["repair_rounds"] > 1
    ):
        raise ValueError("Direct review requires explicit null call limits and at most one repair")
    policies = {kind: Path(registration[kind + "_policy"]).read_text() for kind in policy_kinds}
    semaphore = asyncio.Semaphore(registration["workers"])
    results = {}
    (output / "tasks").mkdir()

    async def one(index: int, entry: dict[str, Any]) -> None:
        async with semaphore:
            result = await curate_one(
                entry,
                output / "tasks" / f"{index:05d}",
                config,
                policies,
                registration["repair_rounds"],
                protocol,
                **(
                    {"repository_limits": repository_limits}
                    if repository_limits is not None
                    else {}
                ),
            )
            results[index] = result
            with (output / "outcomes.jsonl").open("a") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            status = {
                "at_utc": now(),
                "planned": len(entries),
                "closed": len(results),
                "counts": dict(Counter(r["status"] for r in results.values())),
            }
            temporary = output / "progress.tmp"
            temporary.write_text(json.dumps(status, indent=2))
            temporary.replace(output / "progress.json")
            if result["judge_passed"]:
                with (output / "judge_passed_tasks.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "task": result["final_task"],
                                "curation": {k: v for k, v in result.items() if k != "final_task"},
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    await asyncio.gather(*(one(i, entry) for i, entry in enumerate(entries)))
    summary = {
        "at_utc": now(),
        "planned": len(entries),
        "closed": len(results),
        "counts": dict(Counter(r["status"] for r in results.values())),
        "scope": "Semantic task curation, not trajectory or training qualification",
        "all_inputs_unchanged": all(
            sha_file(Path(p)) == h for p, h in registration["input_hashes"].items()
        ),
    }
    summary["cost"] = {
        key: sum(r["cost"][key] for r in results.values())
        for key in [
            "requests",
            "responses",
            "known_costed",
            "unknown",
            "uncosted",
            "non_success",
            "prompt_tokens",
            "completion_tokens",
            "reported_reasoning_tokens_included_in_completion",
        ]
    }
    response_ids = [
        i for r in results.values() for i in r["cost"]["response_ids"] if isinstance(i, str)
    ]
    summary["duplicate_response_ids"] = len(response_ids) - len(set(response_ids))
    save(output / "completed.json", summary)
    return summary
