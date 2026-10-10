import asyncio
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.traces.compress import gemma_rewriter
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.harness import BOUNDED, UNBOUNDED, run_phase1, write_submission
from gemma4_agent.traces.ladder import best_unbounded, climb, native_reasons
from gemma4_agent.traces.tasks import TaskRecord, read_tasks
from gemma4_agent.traces.trajectory import agent_exchanges
from gemma4_agent.traces.verify import gate_task, verify_patch

SERVER_KINDS = frozenset({"rollout", "ladder"})


@dataclass(frozen=True)
class Job:
    kind: str
    task_id: str
    sample: str
    port: int
    campaign: Path
    submission: Path

    @property
    def directory(self) -> Path:
        return self.campaign / "jobs" / self.kind / self.task_id / self.sample


def write_status(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "status.json.tmp"
    temporary.write_text(json.dumps(record, indent=2))
    os.replace(temporary, directory / "status.json")
    return record


def read_status(directory: Path) -> dict[str, Any] | None:
    path = directory / "status.json"
    return json.loads(path.read_text()) if path.is_file() else None


def server_healthy(port: int) -> bool:
    try:
        response = httpx.get(f"http://127.0.0.1:{port}/health", timeout=10.0, trust_env=False)
    except httpx.HTTPError:
        return False
    return response.status_code == 200


def _archive_previous_attempt(directory: Path) -> None:
    if not directory.exists():
        return
    attempt = 1
    while (archived := directory.with_name(f"{directory.name}.attempt{attempt}")).exists():
        attempt += 1
    directory.rename(archived)


def _gate(job: Job, task: TaskRecord) -> dict[str, Any]:
    gate = gate_task(task, job.directory / "work")
    return {"status": "gate_passed" if gate.passed else "gate_failed", "reason": gate.reason}


def _rollout(job: Job, task: TaskRecord) -> dict[str, Any]:
    profile = BOUNDED if job.sample == "bounded" else UNBOUNDED
    submission = job.directory / "submission"
    write_submission(job.submission, submission, profile)
    result = asyncio.run(run_phase1(task, submission, job.directory / "audit", job.port))
    verification = verify_patch(task, result.patch, job.directory / "verify")
    _, compacted = agent_exchanges(job.directory / "audit")
    cost = trace_cost(
        list(result.usages), result.tool_calls, result.command_seconds, compacted=compacted
    )
    return {
        "status": "rollout_done",
        "profile": profile.name,
        "resolved": verification.resolved,
        "phase1": {
            **asdict(result),
            "command_seconds": result.command_seconds,
        },
        "verification": asdict(verification),
        "cost": asdict(cost),
    }


def _ladder(job: Job, task: TaskRecord) -> dict[str, Any]:
    rollouts = job.campaign / "jobs" / "rollout" / task.instance_id
    if not rollouts.is_dir():
        return {"status": "ladder_error", "error": "rollouts_incomplete"}
    runs: dict[str, dict[str, Any]] = {}
    for directory in sorted(rollouts.iterdir()):
        if "." in directory.name:
            continue
        status = read_status(directory)
        if not status or status["status"] != "rollout_done":
            return {"status": "ladder_error", "error": "rollouts_incomplete"}
        runs[directory.name] = status
    if "bounded" in runs and not native_reasons(
        task, runs["bounded"], rollouts / "bounded" / "audit"
    ):
        cost = runs["bounded"]["cost"]
        audit = str(rollouts / "bounded" / "audit")
        return {
            "status": "accepted",
            "level": "native",
            "sample": "bounded",
            "audit": audit,
            "cost_before": cost,
            "cost_after": cost,
            "attempts": [],
        }
    sample = best_unbounded(runs)
    if sample is None:
        return {"status": "no_success"}
    submission = job.directory / "submission"
    write_submission(job.submission, submission, BOUNDED)
    record = climb(
        task, rollouts, sample, job.directory, submission, job.port, gemma_rewriter(job.port)
    )
    return {**record, "cost_before": runs[sample]["cost"]}


def run_job(job: Job) -> dict[str, Any]:
    """Run one stage for one task in this process and record its status."""
    task = read_tasks(job.campaign / "tasks.jsonl")[job.task_id]
    _archive_previous_attempt(job.directory)
    stages = {"gate": _gate, "rollout": _rollout, "ladder": _ladder}
    try:
        if job.kind in SERVER_KINDS and not server_healthy(job.port):
            record = {"status": f"{job.kind}_error", "error": "server_unhealthy"}
        else:
            record = stages[job.kind](job, task)
            if job.kind in SERVER_KINDS and not server_healthy(job.port):
                record = {
                    "status": f"{job.kind}_error",
                    "error": "server_unhealthy_after_run",
                }
    except Exception as error:
        record = {"status": f"{job.kind}_error", "error": repr(error)}
    return write_status(job.directory, {"job": [job.kind, job.task_id, job.sample], **record})
