import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.contracts import CollectionConfig, digest, write_json
from gemma4_agent.trajectories.natural_report import natural_provider_cost
from gemma4_agent.trajectories.task_quality import (
    TaskQualityCase,
    review_task_quality,
    task_quality_request,
)


async def run_task_quality_study(registration_path: Path) -> dict[str, Any]:
    """Run a frozen private task cohort once, with one request per case and no retries."""
    registration = json.loads(registration_path.read_text())
    if (
        registration["scope"] != "private_task_quality_study_v1"
        or registration["training_qualified"] is not False
        or registration["actor_access_to_judgments"] is not False
        or registration["retry_failed_cases"] is not False
    ):
        raise ValueError("Task judge study scope or private-data boundary changed")
    paths = registration["input_hashes"]
    config_path = Path(registration["config"])
    inputs_path = Path(registration["cases"])
    policy_path = Path(registration["policy"])
    if any(str(path) not in paths for path in [config_path, inputs_path, policy_path]):
        raise ValueError("Task study lacks a direct input binding")
    for name, expected in paths.items():
        if digest(Path(name)) != expected:
            raise ValueError("Frozen task study input changed: " + name)
    config = CollectionConfig.model_validate_json(config_path.read_text())
    if config.teacher_protocol not in {"deepseek_api", "deepseek_relay", "deepseek_vllm"}:
        raise ValueError("Task study requires the explicit DeepSeek profile")
    cases = [
        TaskQualityCase.model_validate_json(line) for line in inputs_path.read_text().splitlines()
    ]
    identifiers = [case.task_id for case in cases]
    if (
        not 1 <= len(cases) <= 4096
        or identifiers != registration["ids"]
        or len(set(identifiers)) != len(identifiers)
        or registration["request_limit"] != len(cases)
        or type(registration["workers"]) is not int
        or not 1 <= registration["workers"] <= 2
        or type(registration["case_seconds"]) is not int
        or not 1 <= registration["case_seconds"] <= 1900
    ):
        raise ValueError("Task judge cohort, request ceiling or worker budget changed")
    if registration["purpose"] not in {"calibration", "candidate_task_review"}:
        raise ValueError("Task judge purpose is undeclared")
    policy = policy_path.read_text()
    request_hashes = [
        hashlib.sha256(
            json.dumps(task_quality_request(case, policy), sort_keys=True).encode()
        ).hexdigest()
        for case in cases
    ]
    if len(set(request_hashes)) != len(request_hashes):
        raise ValueError("Task study repeats an identical causal model context")
    if registration["purpose"] == "candidate_task_review":
        for case in cases:
            origin = registration["candidate_bindings"].get(case.task_id, {})
            if origin.get("candidate_for_task_semantic_review") is not True or origin.get(
                "case_sha256"
            ) != digest_case(case):
                raise ValueError("Task case lacks its frozen candidate-catalog binding")
    output = Path(registration["output"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "entered.json", {"registration_sha256": digest(registration_path)})
    semaphore = asyncio.Semaphore(registration["workers"])
    results: dict[str, dict[str, Any]] = {}

    async def judge(index: int, case: TaskQualityCase) -> None:
        async with semaphore:
            directory = output / "artifacts" / f"case-{index:04d}"
            try:
                async with asyncio.timeout(registration["case_seconds"]):
                    verdict = await review_task_quality(config, case, policy, directory)
                row = {"task_id": case.task_id, "status": "completed", "result": verdict}
            except Exception as exc:
                row = {
                    "task_id": case.task_id,
                    "status": "technical_failure",
                    "error": f"{type(exc).__name__}: {exc}",
                    "training_qualified": False,
                }
                write_json(directory / "failure.json", row)
            results[case.task_id] = row
            write_json(output / "status.json", {"planned": len(cases), "closed": len(results)})

    await asyncio.gather(*(judge(index, case) for index, case in enumerate(cases)))
    for name, expected in paths.items():
        if digest(Path(name)) != expected:
            raise ValueError("Frozen task study input changed during review: " + name)
    ordered = [results[case.task_id] for case in cases]
    write_json(output / "outcomes.json", ordered)
    report = {
        "planned": len(cases),
        "closed": len(ordered),
        "statuses": dict(Counter(row["status"] for row in ordered)),
        "task_semantics_passed": sum(
            row.get("result", {}).get("task_semantics_passed", False) for row in ordered
        ),
        "cost": natural_provider_cost(output),
        "purpose": registration["purpose"],
        "training_qualified": False,
        "source_and_semantic_audit_pending": True,
        "causal_request_hashes": request_hashes,
        "judge_outputs_allowed_as_actor_inputs": False,
    }
    write_json(output / "summary.json", report)
    return report


def digest_case(case: TaskQualityCase) -> str:
    return hashlib.sha256(case.model_dump_json().encode()).hexdigest()
