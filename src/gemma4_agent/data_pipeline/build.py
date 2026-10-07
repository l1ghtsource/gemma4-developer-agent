import json
import subprocess
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from gemma4_agent.data_pipeline.collection import collect, collection_report
from gemma4_agent.data_pipeline.discovery import DiscoveryConfig, discover
from gemma4_agent.data_pipeline.fast_collection import fast_collect
from gemma4_agent.data_pipeline.github import GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig, load_config, sha256, write_json
from gemma4_agent.data_pipeline.queue import build_queue


def rate_limit_delay() -> float:
    result = subprocess.run(
        ["gh", "api", "rate_limit"], capture_output=True, text=True, timeout=60, check=False
    )
    if result.returncode:
        raise GitHubUnavailable("Unable to read rate-limit state; resume manually")
    resources = json.loads(result.stdout)["resources"]
    resets = [
        resources[key]["reset"] for key in ("core", "graphql") if resources[key]["remaining"] == 0
    ]
    return max(60.0, max(resets, default=time.time()) - time.time() + 10)


def retry_rate_limit(action: Callable[[], Any], root: Path, stage: str) -> Any:
    for attempt in range(12):
        write_json(
            root / "build-status.json",
            {"status": "running", "stage": stage, "rate_retries": attempt},
        )
        try:
            return action()
        except GitHubUnavailable as error:
            is_rate_limit = "rate limit" in str(error).lower()
            if (not is_rate_limit and (error.kind != "transient" or attempt >= 2)) or attempt == 11:
                raise
            delay = rate_limit_delay() if is_rate_limit else 60
            write_json(
                root / "build-status.json",
                {"status": "rate_limited", "stage": stage, "retry_at_unix": time.time() + delay},
            )
            print(
                json.dumps({"stage": stage, "status": "rate_limited", "wait_s": delay}), flush=True
            )
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline:
                time.sleep(max(0, min(60, deadline - time.monotonic())))
    raise RuntimeError("Rate-limit retry budget exhausted")


def load_completed_discovery(
    config: DiscoveryConfig, reservations: PipelineConfig, manifest: Path, root: Path
) -> dict[str, Any] | None:
    report_path = root / "discovery-report.json"
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text())
    if report.get("status") != "complete":
        return None
    inputs = root / "discovery-config.json"
    pipeline = root / "pipeline-config.json"
    expected = {
        "discovery": config.model_dump(mode="json"),
        "reservations": reservations.model_dump(mode="json"),
        "competition_manifest_sha256": sha256(manifest.read_bytes()),
    }
    if json.loads(inputs.read_text()) != expected:
        raise ValueError("Completed discovery inputs are frozen; use a new output directory")
    if report["discovery_config_sha256"] != sha256(inputs.read_bytes()) or report[
        "pipeline_config_sha256"
    ] != sha256(pipeline.read_bytes()):
        raise ValueError("Completed discovery integrity failure")
    return report


def build(
    config: DiscoveryConfig,
    reservations: PipelineConfig,
    manifest: Path,
    root: Path,
    *,
    since: date,
    until: date,
    pr_limit: int,
    max_tasks: int,
    workers: int = 1,
) -> dict[str, Any]:
    if max_tasks < 1:
        raise ValueError("Build requires a positive total normalization budget")
    try:
        discovery = load_completed_discovery(config, reservations, manifest, root)
        if discovery is None:
            discovery = retry_rate_limit(
                lambda: discover(config, reservations, manifest, root), root, "discovery"
            )
        pipeline = load_config(root / "pipeline-config.json")
        tasks = root / "tasks"
        index = retry_rate_limit(
            lambda: build_queue(pipeline, tasks, since=since, until=until, pr_limit=pr_limit),
            root,
            "pr_index",
        )

        def normalize_budget() -> dict[str, Any]:
            prior = collection_report(tasks)
            remaining = max_tasks - prior["listed"]
            if remaining <= 0:
                return prior
            return collect(pipeline, tasks, limit=300, queued=True, max_tasks=remaining)

        if workers > 1:
            write_json(
                root / "build-status.json",
                {"status": "running", "stage": "normalization", "workers": workers},
            )
            collection = fast_collect(pipeline, tasks, max_tasks=max_tasks, workers=workers)
        else:
            collection = retry_rate_limit(normalize_budget, root, "normalization")
        result = {
            "discovery": discovery,
            "queue": index,
            "collection": collection,
            "normalization_total_budget": max_tasks,
            "teacher_trajectories": "blocked_by_unpassed_A+B_gate",
            "execution_verification": "separate_Linux_worker_required",
            "training_eligible": False,
        }
        write_json(root / "build-report.json", result)
        write_json(
            root / "build-status.json",
            {"status": "complete", "stage": "candidate_collection", "execution_verified": False},
        )
        return result
    except Exception as error:
        write_json(
            root / "build-status.json",
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "resume": "Rerun the same build with frozen inputs",
            },
        )
        raise
