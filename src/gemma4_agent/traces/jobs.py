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
from gemma4_agent.traces.hints import (
    failed_attempt,
    gemma_hint_writer,
    hint_level,
    hinted_samples,
    is_hinted,
    read_hints,
    write_hints,
)
from gemma4_agent.traces.ladder import (
    LEVEL_NAMES,
    best_unbounded,
    climb,
    counted_cost,
    hinted_sources,
    native_reasons,
)
from gemma4_agent.traces.tasks import TaskRecord, read_tasks
from gemma4_agent.traces.trajectory import (
    AGENT_KIND,
    SUMMARY_KIND,
    exchanges,
    load_trajectory,
    message_text,
)
from gemma4_agent.traces.verify import gate_task, verify_patch

SERVER_KINDS = frozenset({"rollout", "ladder", "hints"})
ROLLOUT_SAMPLES = "rollout_samples.json"
HINT_PROBE_CHARS = 40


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


def rollout_samples(unbounded: int, *, bounded: bool = True) -> list[str]:
    return [*(["bounded"] if bounded else []), *(f"u{index}" for index in range(1, unbounded + 1))]


def unbounded_samples(campaign: Path) -> int | None:
    """The largest unbounded sample count any rollout stage was started with."""
    path = campaign / ROLLOUT_SAMPLES
    return int(json.loads(path.read_text())["unbounded_samples"]) if path.is_file() else None


def archive_previous_attempt(directory: Path) -> None:
    if not directory.exists():
        return
    attempt = 1
    while (archived := directory.with_name(f"{directory.name}.attempt{attempt}")).exists():
        attempt += 1
    directory.rename(archived)


def _gate(job: Job, task: TaskRecord) -> dict[str, Any]:
    gate = gate_task(task, job.directory / "work")
    return {"status": "gate_passed" if gate.passed else "gate_failed", "reason": gate.reason}


def _rollout_hint(job: Job, task: TaskRecord) -> str:
    """The hint a hinted sample runs with; an unhinted sample has none."""
    if not is_hinted(job.sample):
        return ""
    level = hint_level(job.sample)
    hint = read_hints(job.campaign).get(task.instance_id, {}).get(level)
    if not hint:
        raise ValueError(f"No {level} hint for {task.instance_id} in hints.jsonl")
    return hint


def hint_reached_agent(audit: Path, hint: str) -> bool:
    """The first agent request starts to carry the hint; true when no request was recorded.

    Only the first 40 characters are compared, so a prompt that wraps or cuts a long hint passes.
    """
    agent = [item for item in exchanges(audit) if item.kind == AGENT_KIND]
    if not agent:
        return True
    prompt = " ".join(message_text(m.get("content")) for m in agent[0].request["messages"])
    return " ".join(hint.split())[:HINT_PROBE_CHARS] in " ".join(prompt.split())


def _rollout(job: Job, task: TaskRecord) -> dict[str, Any]:
    hint = _rollout_hint(job, task)
    profile = BOUNDED if job.sample == "bounded" else UNBOUNDED
    submission = job.directory / "submission"
    write_submission(job.submission, submission, profile)
    given = {"hint": hint} if hint else {}
    result = asyncio.run(run_phase1(task, submission, job.directory / "audit", job.port, **given))
    if hint and not hint_reached_agent(job.directory / "audit", hint):
        # Without the hint in the prompt the run is an unhinted run under a hinted name.
        raise RuntimeError(
            "The hint is absent from the first agent request; check how swegemma renders hints_text"
        )
    verification = verify_patch(task, result.patch, job.directory / "verify")
    summaries = sum(item.kind == SUMMARY_KIND for item in exchanges(job.directory / "audit"))
    # An incomplete clock may record fewer usages than the audit shows; acceptance rejects it then.
    cost = trace_cost(
        list(result.usages),
        result.tool_calls,
        result.command_seconds,
        summaries=min(summaries, len(result.usages)),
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
        **({"hint_level": hint_level(job.sample), "hint": hint} if hint else {}),
    }


def _hints(job: Job, task: TaskRecord) -> dict[str, Any]:
    rollouts = job.campaign / "jobs" / "rollout" / task.instance_id
    runs = {
        directory.name: status
        for directory in (sorted(rollouts.iterdir()) if rollouts.is_dir() else [])
        if "." not in directory.name and (status := read_status(directory))
    }
    attempt = failed_attempt(runs)
    records = write_hints(task, attempt, gemma_hint_writer(job.port))
    return {
        "status": "hints_done",
        "failed_sample": attempt.sample if attempt else None,
        "records": [asdict(record) for record in records],
    }


def _ladder(job: Job, task: TaskRecord) -> dict[str, Any]:
    rollouts = job.campaign / "jobs" / "rollout" / task.instance_id
    incomplete = {"status": "ladder_error", "error": "rollouts_incomplete"}
    if not rollouts.is_dir():
        return incomplete
    runs: dict[str, dict[str, Any]] = {}
    for directory in sorted(rollouts.iterdir()):
        if "." in directory.name:
            continue
        status = read_status(directory)
        if not status or status["status"] != "rollout_done":
            return incomplete
        runs[directory.name] = status
    expected = unbounded_samples(job.campaign)
    if expected is not None and any(name not in runs for name in rollout_samples(expected)):
        return incomplete
    if any(is_hinted(name) for name in runs):
        planned = hinted_samples(read_hints(job.campaign).get(task.instance_id, {}))
        if any(name not in runs for name in planned):
            return incomplete
    sources: list[tuple[str, tuple[str, ...]]] = []
    bounded = runs.get("bounded")
    if bounded is not None and bounded["resolved"]:
        audit = rollouts / "bounded" / "audit"
        if not native_reasons(task, bounded, audit):
            trajectory = load_trajectory(audit, task.instance_id, "bounded")
            cost = asdict(counted_cost(bounded, trajectory))
            return {
                "status": "accepted",
                "level": "native",
                "sample": "bounded",
                "audit": str(audit),
                "cost_before": cost,
                "cost_after": cost,
                "attempts": [],
            }
        # Its L0 is the native trajectory, already judged without scripted token counts.
        sources.append(("bounded", LEVEL_NAMES[1:]))
    if unbounded := best_unbounded(runs):
        sources.append((unbounded, LEVEL_NAMES))
    if not sources:
        # Only hinted runs resolved it: never native, because a native run contains the hint.
        sources = [(sample, LEVEL_NAMES) for sample in hinted_sources(runs)]
    if not sources:
        return {"status": "no_success"}
    submission = job.directory / "submission"
    write_submission(job.submission, submission, BOUNDED)
    attempts: list[dict[str, Any]] = []
    record: dict[str, Any] = {}
    for sample, levels in sources:
        hint = runs[sample].get("hint", "") if is_hinted(sample) else ""
        if is_hinted(sample) and not hint:
            return {
                "status": "ladder_error",
                "error": "hint_missing",
                "sample": sample,
                "attempts": attempts,
            }
        record = climb(
            task,
            rollouts,
            sample,
            job.directory / sample,
            submission,
            job.port,
            gemma_rewriter(job.port),
            levels=levels,
            **({"hint": hint} if hint else {}),
        )
        attempts += record["attempts"]
        source = load_trajectory(rollouts / sample / "audit", task.instance_id, sample)
        cost_before = asdict(counted_cost(runs[sample], source))
        record = {**record, "attempts": attempts, "cost_before": cost_before}
        if hint:
            record["hint_level"] = hint_level(sample)
        if record["status"] != "not_fit":
            break
    return record


def run_job(job: Job) -> dict[str, Any]:
    """Run one stage for one task in this process and record its status."""
    task = read_tasks(job.campaign / "tasks.jsonl")[job.task_id]
    archive_previous_attempt(job.directory)
    stages = {"gate": _gate, "rollout": _rollout, "ladder": _ladder, "hints": _hints}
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
