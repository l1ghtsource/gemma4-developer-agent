import math
import random
import re
from pathlib import Path
from typing import Any

from gemma4_agent.traces.jobs import read_status
from gemma4_agent.traces.report import distribution
from gemma4_agent.traces.tasks import read_tasks

COST_METRICS = ("l4_seconds", "tool_calls", "output_tokens")
UNBOUNDED_SAMPLE = re.compile(r"u\d+")
NEVER_SHARE = 0.15


def _done(campaign: Path, task_id: str, sample: str) -> dict[str, Any] | None:
    status = read_status(campaign / "jobs/rollout" / task_id / sample)
    return status if status and status.get("status") == "rollout_done" else None


def _student_runs(student: Path, task_id: str) -> list[dict[str, Any]]:
    """The runs u1..uN of the task, N the u* directories present; none if any is unfinished."""
    root = student / "jobs/rollout" / task_id
    count = sum(
        directory.is_dir() and UNBOUNDED_SAMPLE.fullmatch(directory.name) is not None
        for directory in (root.iterdir() if root.is_dir() else [])
    )
    runs = []
    for index in range(1, count + 1):
        run = _done(student, task_id, f"u{index}")
        if run is None:
            return []
        runs.append(run)
    return runs


def cluster_interval(
    effects: dict[str, float],
    repos: dict[str, str],
    replicates: int = 2000,
    seed: int = 548,
) -> tuple[float, float]:
    """95% interval of the summed effect, resampling repositories with replacement.

    The resampling follows `gemma4_agent.training.compare.cluster_interval` for a float effect.
    """
    clusters: dict[str, list[str]] = {}
    for task in sorted(effects):
        clusters.setdefault(repos[task], []).append(task)
    names = sorted(clusters)
    rng = random.Random(seed)
    values = []
    for _ in range(replicates):
        sample = [rng.choice(names) for _ in names]
        values.append(math.fsum(effects[task] for name in sample for task in clusters[name]))
    values.sort()
    return float(values[int(0.025 * replicates)]), float(values[int(0.975 * replicates) - 1])


def _cost_summary(statuses: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "runs": len(statuses),
        "timeouts": sum(
            "exceeded session timeout"
            in str((status.get("phase1") or {}).get("error") or "").lower()
            for status in statuses
        ),
        **{
            metric: distribution([float(status["cost"].get(metric, 0)) for status in statuses])
            for metric in COST_METRICS
        },
    }


def teacher_report(
    teacher: Path, student: Path, replicates: int = 2000, seed: int = 548
) -> dict[str, Any]:
    """Compare one teacher run per task with the student's unbounded runs on the same tasks."""
    tasks = read_tasks(teacher / "tasks.jsonl")
    teacher_runs = {t: run for t in tasks if (run := _done(teacher, t, "u1")) is not None}
    student_runs = {t: runs for t in tasks if (runs := _student_runs(student, t))}
    compared = sorted(set(teacher_runs) & set(student_runs))
    per_task = {
        task_id: {
            "teacher": bool(teacher_runs[task_id]["resolved"]),
            "k": sum(bool(run["resolved"]) for run in student_runs[task_id]),
            "n": len(student_runs[task_id]),
        }
        for task_id in compared
    }

    def share(value: float) -> float:
        return value / len(compared) if compared else 0.0

    never = [t for t in compared if per_task[t]["k"] == 0]
    teacher_on_never = [t for t in never if per_task[t]["teacher"]]
    teacher_lost = [
        t for t in compared if not per_task[t]["teacher"] and per_task[t]["k"] == per_task[t]["n"]
    ]
    effects = {t: per_task[t]["teacher"] - per_task[t]["k"] / per_task[t]["n"] for t in compared}
    teacher_pass1 = share(sum(per_task[t]["teacher"] for t in compared))
    student_pass_at_n = share(sum(per_task[t]["k"] > 0 for t in compared))
    required = math.ceil(NEVER_SHARE * len(never))
    criteria = {
        "pass1_at_least_student_pass_at_n": teacher_pass1 >= student_pass_at_n,
        "solves_15pct_of_student_never": len(teacher_on_never) >= required,
    }
    return {
        "teacher_done": len(teacher_runs),
        "student_done": len(student_runs),
        "teacher_missing": sorted(set(tasks) - set(teacher_runs)),
        "tasks": len(compared),
        "per_task": per_task,
        "teacher_pass1": teacher_pass1,
        "student_pass1": share(sum(per_task[t]["k"] / per_task[t]["n"] for t in compared)),
        "student_pass_at_n": student_pass_at_n,
        "student_never": len(never),
        "student_never_ids": never,
        "teacher_on_student_never": len(teacher_on_never),
        "teacher_on_student_never_ids": teacher_on_never,
        "teacher_lost_student_always": len(teacher_lost),
        "teacher_lost_student_always_ids": teacher_lost,
        "required_on_student_never": required,
        "difference": math.fsum(effects.values()),
        "interval": cluster_interval(
            effects, {t: tasks[t].repo for t in compared}, replicates, seed
        ),
        "criteria": {**criteria, "useful": all(criteria.values())},
        "teacher_cost": _cost_summary([teacher_runs[t] for t in compared]),
        "student_cost": _cost_summary([run for t in compared for run in student_runs[t]]),
    }


def _yes(value: bool) -> str:
    return "yes" if value else "no"


def _ids(ids: list[str]) -> str:
    return ", ".join(ids) or "none"


def render_teacher(report: dict[str, Any]) -> str:
    low, high = report["interval"]
    criteria = report["criteria"]
    lines = [
        "# Teacher comparison",
        "",
        f"Tasks: {report['tasks']}; teacher pass@1 {report['teacher_pass1']:.3f}, "
        f"student pass@1 {report['student_pass1']:.3f}, "
        f"student pass@n {report['student_pass_at_n']:.3f}; "
        f"teacher minus student pass@1 is {report['difference']:+.2f} solved tasks, "
        f"95% repository-cluster interval {low:+.2f} to {high:+.2f}; "
        f"useful: {_yes(criteria['useful'])}.",
        "",
        "| Arm | Runs | pass@1 | Timeouts | L4 s median / p90 | Tool calls median / p90 "
        "| Output tokens median / p90 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cost, pass1 in (
        ("teacher", report["teacher_cost"], report["teacher_pass1"]),
        ("student", report["student_cost"], report["student_pass1"]),
    ):
        lines.append(
            f"| {name} | {cost['runs']} | {pass1:.3f} | {cost['timeouts']} "
            f"| {cost['l4_seconds']['median']:.1f} / {cost['l4_seconds']['p90']:.1f} "
            f"| {cost['tool_calls']['median']:.0f} / {cost['tool_calls']['p90']:.0f} "
            f"| {cost['output_tokens']['median']:.0f} / {cost['output_tokens']['p90']:.0f} |"
        )
    lines += [
        "",
        "Criteria:",
        "",
        "- pass1_at_least_student_pass_at_n: "
        f"{_yes(criteria['pass1_at_least_student_pass_at_n'])} "
        f"(teacher {report['teacher_pass1']:.3f}, student pass@n {report['student_pass_at_n']:.3f})",
        f"- solves_15pct_of_student_never: {_yes(criteria['solves_15pct_of_student_never'])} "
        f"(teacher solved {report['teacher_on_student_never']} of {report['student_never']}, "
        f"needs {report['required_on_student_never']})",
        f"- useful: {_yes(criteria['useful'])}",
        "",
        f"Teacher solved, student never: {_ids(report['teacher_on_student_never_ids'])}",
        "",
        f"Teacher failed, student always solved: {_ids(report['teacher_lost_student_always_ids'])}",
        "",
        f"Student never solved: {_ids(report['student_never_ids'])}",
        "",
        f"Teacher without a finished run: {_ids(report['teacher_missing'])}",
        "",
    ]
    return "\n".join(lines)
