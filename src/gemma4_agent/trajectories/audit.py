import gzip
import json
from pathlib import Path
from statistics import mean
from typing import Any

from gemma4_agent.trajectories.budgets import check_limits, training_encoding
from gemma4_agent.trajectories.contracts import CollectionConfig, digest, write_json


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


def audit_export(root: Path, *, require_complete: bool = False) -> dict[str, Any]:
    from transformers import AutoTokenizer

    config = CollectionConfig.model_validate_json((root / "config.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
    if (
        digest(root / "config.json") != manifest["config_sha256"]
        or digest(root / "tasks.jsonl") != manifest["tasks_sha256"]
    ):
        raise ValueError("Audit found mutated collection inputs")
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
            solve = json.loads((long_dir / "solve.json").read_text())
            compressor = json.loads((short_dir / "usage.json").read_text())
            if (
                solve["error"]
                or not solve["provider"]["usage_complete"]
                or not compressor["usage_complete"]
            ):
                raise ValueError("Incomplete or interrupted provider usage")
            for artifact, key in [
                (short_dir / "patch.diff", "patch_sha256"),
                (short_dir / "observations.json", "replay_sha256"),
                (short_dir / "verification/result.json", "verification_sha256"),
                (long_dir / "solve.json", "teacher_usage_sha256"),
                (short_dir / "usage.json", "compressor_usage_sha256"),
            ]:
                if digest(artifact) != record[key]:
                    raise ValueError("Accepted trajectory artifact changed: " + artifact.name)
            if record["cohort_sha256"] != digest(root / "manifest.json"):
                raise ValueError("Trajectory refers to a different cohort")
            for verification in [
                long_dir / "verification/result.json",
                short_dir / "verification/result.json",
            ]:
                verdict = json.loads(verification.read_text())
                if (
                    not verdict["passed"]
                    or len(verdict["repeats"]) != 2
                    or not all(r["passed"] for r in verdict["repeats"])
                ):
                    raise ValueError("Missing repeated independent verification")
            observations = json.loads((short_dir / "observations.json").read_text())
            ledger = [
                json.loads(line) for line in (short_dir / "tools.jsonl").read_text().splitlines()
            ]
            if len(ledger) != len(observations) or any(
                r["origin"] != "executed_in_fresh_native_container" for r in ledger
            ):
                raise ValueError("Replay is not one fresh execution per proposed action")
            if any(a["result"] != b["result"] for a, b in zip(ledger, observations, strict=True)):
                raise ValueError("Replay observations differ from executed tool ledger")
            seconds = sum(row["wall_s"] for row in observations)
            budget = check_limits(
                tokenizer, record["messages"], record["tools"], config.student, seconds
            )
            encoding = training_encoding(tokenizer, record["messages"], record["tools"])
            if not budget["passed"] or record["encoding"] != encoding:
                raise ValueError(
                    "Gemma budgets or assistant-only labels failed independent recomputation"
                )
            accepted.append(record)
        except (ValueError, KeyError, OSError) as exc:
            rejections.append({"instance_id": task["instance_id"], "reason": str(exc)})
    if require_complete and completed != config.tasks:
        raise ValueError(f"Only {completed}/{config.tasks} outcomes are complete")
    costs = [row["budget"]["virtual_l4_s"] for row in accepted]
    report = {
        "schema": "teacher_sft_audit_v1",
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
    destination = root / "sft-audited.jsonl"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted))
    temporary.replace(destination)
    report["sft_sha256"] = digest(destination)
    write_json(root / "sft-audit.json", report)
    return report
