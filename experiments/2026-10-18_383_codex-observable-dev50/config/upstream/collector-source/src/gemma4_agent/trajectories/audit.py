import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from gemma4_agent.data_pipeline.junit import parse_junit
from gemma4_agent.trajectories.budgets import check_limits, training_encoding
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactPlan,
    digest,
    json_digest,
    write_json,
)
from gemma4_agent.trajectories.verifier import accepted_tests, production_patch, read_patch


def check_replay_lineage(
    record: dict[str, Any],
    task: dict[str, Any],
    policy: str,
    tools: list[dict[str, Any]],
    plan: CompactPlan,
    ledger: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    *,
    guarded_file_tools: bool = False,
    guarded_source_edits: bool = False,
) -> None:
    """Bind SFT actions and observations to the executed compact plan."""
    if any(record[key] != task[key] for key in ("instance_id", "repo", "base_commit")):
        raise ValueError("SFT identity differs from the frozen task")
    messages = record["messages"]
    if (
        len(messages) < 2
        or messages[0] != {"role": "system", "content": policy}
        or messages[1].get("role") != "user"
        or not task["problem_statement"]
        or task["problem_statement"] not in messages[1].get("content", "")
    ):
        raise ValueError("SFT policy or original issue delivery changed")
    if record["tools"] != tools:
        raise ValueError("SFT tool declarations differ from the teacher contract")
    if len(plan.steps) != len(ledger) or len(ledger) != len(observations):
        raise ValueError("Replay is not one real observation per proposed action")
    from gemma4_agent.trajectories.tool_guards import check_guard_ledger, replay_origin_observed

    if guarded_source_edits and not guarded_file_tools:
        raise ValueError("Source edit guards require the public file-write contract")
    if guarded_file_tools:
        check_guard_ledger(ledger, guarded_source_edits=guarded_source_edits)
    expected = messages[:2].copy()
    for index, (step, execution, observation) in enumerate(
        zip(plan.steps, ledger, observations, strict=True)
    ):
        identifier = "replay_" + str(index)
        if (
            not replay_origin_observed(
                execution,
                ledger[:index],
                guarded_file_tools=guarded_file_tools,
                guarded_source_edits=guarded_source_edits,
            )
            or execution["tool"] != step.tool_name
            or execution["arguments"] != step.arguments
            or execution["positional"]
            or execution["result"] != observation["result"]
            or observation["tool_call_id"] != identifier
        ):
            raise ValueError("Compact plan differs from the fresh execution ledger")
        expected.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": step.analysis,
                    "tool_calls": [
                        {
                            "id": identifier,
                            "type": "function",
                            "function": {"name": step.tool_name, "arguments": step.arguments},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": identifier,
                    "name": step.tool_name,
                    "content": json.dumps(observation["result"], ensure_ascii=False),
                },
            ]
        )
    if plan.final:
        expected.append({"role": "assistant", "content": plan.final})
    if messages != expected:
        raise ValueError("SFT messages differ from actual replay actions or observations")


def check_verification_lineage(directory: Path, patch: Path, evidence: Path) -> None:
    """Recompute native acceptance from both fresh JUnit files and pinned requirements."""
    verdict = json.loads((directory / "result.json").read_text())
    original = json.loads((evidence / "verification.json").read_text())
    candidate = json.loads((evidence / "candidate.json").read_text())
    production_patch(read_patch(patch), set(candidate["test_paths"]))
    if (
        not verdict["passed"]
        or len(verdict["repeats"]) != 2
        or verdict["patch_sha256"] != digest(patch)
    ):
        raise ValueError("Independent verification refers to a different or unverified patch")
    observed = []
    for index, repeat in enumerate(verdict["repeats"]):
        tests = parse_junit(directory / f"junit-{index}.xml")
        passed, reasons = accepted_tests(tests, repeat["exit_code"], original)
        if not passed or not repeat["passed"] or tests != repeat["tests"] or repeat["reasons"]:
            raise ValueError("Independent native acceptance failed: " + "; ".join(reasons))
        observed.append(tests)
    if observed[0] != observed[1]:
        raise ValueError("Independent verification repeats disagree")


def check_provider_lineage(directory: Path, summary: dict[str, Any]) -> None:
    """Require one completed, costed response per journaled provider request."""
    requests: Counter[str] = Counter()
    with gzip.open(directory / "requests.jsonl.gz", "rt") as stream:
        for index, row in enumerate(map(json.loads, stream)):
            if row["index"] != index:
                raise ValueError("Provider request journal has a missing or duplicate index")
            requests[json_digest(row["request"])] += 1
    responses: Counter[str] = Counter()
    calls = []
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        for index, row in enumerate(map(json.loads, stream)):
            response = row["response"]
            usage = response.get("usage") if isinstance(response, dict) else None
            if (
                row["index"] != index
                or not 200 <= row["status_code"] < 300
                or not isinstance(usage, dict)
                or any(
                    not isinstance(usage.get(key), int) or usage[key] < 0
                    for key in ("prompt_tokens", "completion_tokens")
                )
            ):
                raise ValueError("Provider journal contains an incomplete or uncosted response")
            responses[json_digest(row["request"])] += 1
            calls.append({"index": index, "wall_s": row["wall_s"], "usage": usage})
    if (
        not calls
        or requests != responses
        or summary["calls"] != calls
        or summary["n_requests"] != len(calls)
        or summary["n_calls"] != len(calls)
        or summary["unfinished_requests"]
        or not summary["usage_complete"]
    ):
        raise ValueError("Provider usage summary differs from complete request/response journals")


def usage_cost(root: Path) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    for path in sorted((root / "artifacts").rglob("provider.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            for record in map(json.loads, stream):
                response = record["response"]
                usage = response.get("usage") if isinstance(response, dict) else None
                calls.append(
                    {
                        "stage": str(path.relative_to(root).parent),
                        "wall_s": record["wall_s"],
                        "usage": usage,
                    }
                )
    known = [
        row
        for row in calls
        if isinstance(row["usage"], dict)
        and all(
            isinstance(row["usage"].get(key), int) for key in ("prompt_tokens", "completion_tokens")
        )
    ]
    interrupted = []
    unfinished = []
    for path in sorted((root / "artifacts").rglob("requests.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            requests = sum(1 for _ in stream)
        responses = path.with_name("provider.jsonl.gz")
        if responses.exists():
            with gzip.open(responses, "rt") as stream:
                completed = sum(1 for _ in stream)
        else:
            completed = 0
        if requests != completed:
            unfinished.append(
                {
                    "stage": str(path.relative_to(root).parent),
                    "requests": requests,
                    "responses": completed,
                    "additional_usage": None,
                }
            )
    for path in sorted((root / "artifacts").rglob("solve.json")):
        record = json.loads(path.read_text())
        if record.get("error"):
            interrupted.append(
                {
                    "stage": str(path.relative_to(root).parent),
                    "error": record["error"],
                    "additional_usage": None,
                }
            )
    return {
        "observed_calls": len(calls),
        "calls_with_usage": len(known),
        "prompt_tokens_known": sum(row["usage"].get("prompt_tokens", 0) for row in known),
        "completion_tokens_known": sum(row["usage"].get("completion_tokens", 0) for row in known),
        "reasoning_tokens_known": sum(
            (row["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            for row in known
        ),
        "sum_call_wall_s": sum(row["wall_s"] for row in calls),
        "interrupted_calls_possible": interrupted,
        "unfinished_requests": unfinished,
        "complete_cost": len(known) == len(calls) and not interrupted and not unfinished,
        "note": "Summed call latency includes concurrent queue time; it is not GPU-hours or an API-price estimate. Missing interrupted usage stays unknown.",
    }


def audit_export(
    root: Path, *, require_complete: bool = False, destination: Path | None = None
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    config = CollectionConfig.model_validate_json((root / "config.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    if (
        digest(root / "config.json") != manifest["config_sha256"]
        or digest(root / "tasks.jsonl") != manifest["tasks_sha256"]
    ):
        raise ValueError("Audit found mutated collection inputs")
    for name, expected in manifest.get("policy_hashes", {}).items():
        if digest(root / "policy" / name) != expected:
            raise ValueError("Audit found a mutated policy: " + name)
    tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
    if tokenizer is None:
        raise ValueError("Gemma tokenizer could not be loaded")
    accepted = []
    completed = 0
    rejections = []
    for task in tasks:
        output = root / "artifacts" / task["instance_id"]
        checkpoint = output / "result.json"
        if not checkpoint.exists():
            continue
        completed += 1
        outcome = json.loads(checkpoint.read_text())
        if not outcome["accepted"]:
            continue
        try:
            path = Path(outcome["sft"])
            path.resolve().relative_to(output.resolve())
            record = json.loads(path.read_text())
            short_dir, long_dir = path.parent, path.parent.parent
            binding = manifest["bindings"][task["instance_id"]]
            evidence = Path(binding["evidence"])
            if (
                long_dir.name != f"teacher-{record['teacher_attempt']}"
                or short_dir.name != f"compressed-{record['compression_attempt']}"
                or record["license_spdx"] != binding["license"]
                or digest(evidence / "verification.json") != binding["verification_sha256"]
            ):
                raise ValueError("SFT ancestry or pinned native evidence changed")
            for name, expected in binding.get("evidence_hashes", {}).items():
                if digest(evidence / name) != expected:
                    raise ValueError("Pinned native evidence changed: " + name)
            solve = json.loads((long_dir / "solve.json").read_text())
            compressor = json.loads((short_dir / "usage.json").read_text())
            guided = config.mode == "reference_guided"
            if solve["error"] or not compressor["usage_complete"]:
                raise ValueError("Incomplete or interrupted provider usage")
            if guided:
                from gemma4_agent.trajectories.guided import audit_reference_input

                audit_reference_input(root, task, record, long_dir, short_dir, config)
            else:
                if not solve["provider"]["usage_complete"]:
                    raise ValueError("Incomplete teacher provider usage")
                check_provider_lineage(long_dir, solve["provider"])
                if config.mode == "reference_rollout":
                    from gemma4_agent.trajectories.rollout_audit import audit_rollout_record

                    audit_rollout_record(root, task, record, long_dir, short_dir, config)
            check_provider_lineage(short_dir, compressor)
            for artifact, key in [
                (short_dir / "patch.diff", "patch_sha256"),
                (short_dir / "observations.json", "replay_sha256"),
                (short_dir / "verification/result.json", "verification_sha256"),
                (
                    long_dir / "solve.json",
                    "reference_preparation_sha256" if guided else "teacher_usage_sha256",
                ),
                (short_dir / "usage.json", "compressor_usage_sha256"),
            ]:
                if digest(artifact) != record[key]:
                    raise ValueError("Accepted trajectory artifact changed: " + artifact.name)
            if record["cohort_sha256"] != digest(root / "manifest.json"):
                raise ValueError("Trajectory refers to a different cohort")
            for attempt_dir in (long_dir, short_dir):
                check_verification_lineage(
                    attempt_dir / "verification", attempt_dir / "patch.diff", evidence
                )
            observations = json.loads((short_dir / "observations.json").read_text())
            ledger = [
                json.loads(line) for line in (short_dir / "tools.jsonl").read_text().splitlines()
            ]
            check_replay_lineage(
                record,
                task,
                (root / "policy/student/prompts/system.md").read_text(),
                solve["tools"],
                CompactPlan.model_validate_json((short_dir / "plan.json").read_text()),
                ledger,
                observations,
                guarded_file_tools=config.guarded_file_tools,
                guarded_source_edits=config.guarded_source_edits,
            )
            seconds = sum(row["wall_s"] for row in observations)
            budget = check_limits(
                tokenizer, record["messages"], record["tools"], config.student, seconds
            )
            encoding = training_encoding(tokenizer, record["messages"], record["tools"])
            if not budget["passed"] or record["budget"] != budget or record["encoding"] != encoding:
                raise ValueError(
                    "Stored Gemma budgets or assistant-only labels failed independent recomputation"
                )
            if config.rationale_mode == "causal_reasoning":
                from gemma4_agent.trajectories.quality import reasoning_mask_errors

                errors = reasoning_mask_errors(record, tokenizer)
                if errors:
                    raise ValueError("Reasoning target coverage failed: " + "; ".join(errors))
            accepted.append(record)
        except (ValueError, KeyError, OSError) as exc:
            rejections.append({"instance_id": task["instance_id"], "reason": str(exc)})
    if require_complete and completed != config.tasks:
        raise ValueError(f"Only {completed}/{config.tasks} outcomes are complete")
    costs = [row["budget"]["virtual_l4_s"] for row in accepted]
    report = {
        "schema": "teacher_sft_audit_v2",
        "mode": config.mode,
        "planned": config.tasks,
        "completed": completed,
        "accepted": len(accepted),
        "additional_audit_rejections": rejections,
        "complete": completed == config.tasks,
        "provider_cost": usage_cost(root),
        "estimated_student_mean_l4_s": mean(costs) if costs else None,
        "estimated_student_120_task_s_with_reserve": 120 * mean(costs) + 7200 if costs else None,
        "estimated_runtime_reserve_passed": bool(costs) and 120 * mean(costs) + 7200 <= 43200,
        "real_l4_qualified": False,
    }
    output = destination or root
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "sft-audited.jsonl"
    temporary = dataset.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted))
    temporary.replace(dataset)
    report["sft_sha256"] = digest(dataset)
    report["source_cohort"] = str(root)
    report["lineage_contract"] = "declared_recomputed_guards_or_native_v1"
    write_json(output / "sft-audit.json", report)
    if config.version in {"teacher_factory_v6", "teacher_factory_v7"}:
        approved = output / "sft-approved.jsonl"
        approved.write_bytes(dataset.read_bytes())
        write_json(
            output / "automatic-approval.json",
            {
                "schema": "automatic_sft_approval_v1",
                "approval_policy": "automated_v7_reasoning_no_manual_selection"
                if config.rationale_mode == "causal_reasoning"
                else "automated_v6_no_manual_selection",
                "planned": config.tasks,
                "completed": completed,
                "accepted": len(accepted),
                "complete": report["complete"],
                "dataset_sha256": digest(approved),
                "cohort_sha256": digest(root / "manifest.json"),
                "audit_sha256": digest(output / "sft-audit.json"),
                "lineage_contract": report["lineage_contract"],
                "source_cohort": str(root),
                "provider_cost": report["provider_cost"],
                "manual_selection": False,
                "reasoning_targets": config.rationale_mode == "causal_reasoning",
                "quality_scope": "Native-verified causal reasoning and action training; prefix-grounded annotations are reconstructed, reviewers remain fallible. No student quality claim."
                if config.rationale_mode == "causal_reasoning"
                else "Native-verified causal action training; automatic semantic reviewers are fallible. No student quality claim.",
            },
        )
    return report
