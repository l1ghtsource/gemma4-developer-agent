import random
from pathlib import Path
from typing import Any

from gemma4_agent.traces.jobs import read_status
from gemma4_agent.traces.report import distribution
from gemma4_agent.traces.tasks import read_tasks

THRESHOLD = 0.05


def load_arm(campaign: Path) -> dict[str, dict[str, Any]]:
    """The bounded rollout status of every task of the campaign that finished its rollout."""
    arm = {}
    for task_id in read_tasks(campaign / "tasks.jsonl"):
        status = read_status(campaign / "jobs/rollout" / task_id / "bounded")
        if status and status.get("status") == "rollout_done":
            arm[task_id] = status
    return arm


def paired(control: dict[str, bool], candidate: dict[str, bool]) -> dict[str, Any]:
    shared = sorted(set(control) & set(candidate))
    gained = [t for t in shared if candidate[t] and not control[t]]
    lost = [t for t in shared if control[t] and not candidate[t]]
    return {
        "tasks": len(shared),
        "control_resolved": sum(control[t] for t in shared),
        "candidate_resolved": sum(candidate[t] for t in shared),
        "gained": gained,
        "lost": lost,
        "net": len(gained) - len(lost),
    }


def cluster_interval(
    control: dict[str, bool],
    candidate: dict[str, bool],
    repos: dict[str, str],
    replicates: int = 2000,
    seed: int = 548,
) -> tuple[float, float]:
    """95% interval of the resolved difference, resampling repositories with replacement."""
    shared = sorted(set(control) & set(candidate))
    clusters: dict[str, list[str]] = {}
    for task in shared:
        clusters.setdefault(repos[task], []).append(task)
    names = sorted(clusters)
    rng = random.Random(seed)
    values = []
    for _ in range(replicates):
        sample = [rng.choice(names) for _ in names]
        values.append(
            sum(int(candidate[t]) - int(control[t]) for name in sample for t in clusters[name])
        )
    values.sort()
    return float(values[int(0.025 * replicates)]), float(values[int(0.975 * replicates) - 1])


def decision(net: int, n: int, interval: tuple[float, float]) -> str:
    if net >= THRESHOLD * n and interval[0] > 0:
        return "signal"
    if net <= -THRESHOLD * n:
        return "hurts"
    return "no_effect"


def arm_metrics(statuses: list[dict[str, Any]]) -> dict[str, Any]:
    costs = [status["cost"] for status in statuses]
    return {
        "tasks": len(statuses),
        "resolved": sum(bool(status["resolved"]) for status in statuses),
        "timeouts": sum(
            "exceeded session timeout" in str(status["phase1"].get("error") or "").lower()
            for status in statuses
        ),
        **{
            metric: distribution([float(cost.get(metric, 0)) for cost in costs])
            for metric in ("l4_seconds", "tool_calls", "output_tokens", "summaries")
        },
    }


def report(control_campaign: Path, candidate_campaign: Path) -> dict[str, Any]:
    control, candidate = load_arm(control_campaign), load_arm(candidate_campaign)
    shared = sorted(set(control) & set(candidate))
    tasks = read_tasks(control_campaign / "tasks.jsonl")
    outcome_control = {t: bool(control[t]["resolved"]) for t in shared}
    outcome_candidate = {t: bool(candidate[t]["resolved"]) for t in shared}
    pair = paired(outcome_control, outcome_candidate)
    interval = cluster_interval(
        outcome_control, outcome_candidate, {t: tasks[t].repo for t in shared}
    )
    return {
        "coverage": {
            "selected": len(tasks),
            "control_done": len(control),
            "candidate_done": len(candidate),
            "shared": len(shared),
            "only_control": sorted(set(control) - set(candidate)),
            "only_candidate": sorted(set(candidate) - set(control)),
        },
        "paired": pair,
        "interval": interval,
        "decision": decision(pair["net"], pair["tasks"], interval),
        "control": arm_metrics([control[t] for t in shared]),
        "candidate": arm_metrics([candidate[t] for t in shared]),
    }


def render(result: dict[str, Any]) -> str:
    pair, low_high, coverage = result["paired"], result["interval"], result["coverage"]
    lines = [
        "# LoRA signal check",
        "",
        f"Tasks: {pair['tasks']}; control {pair['control_resolved']}, candidate {pair['candidate_resolved']}; "
        f"gained {len(pair['gained'])}, lost {len(pair['lost'])}, net {pair['net']:+d}; "
        f"95% repository-cluster interval {low_high[0]:+.0f} to {low_high[1]:+.0f}; decision: {result['decision']}.",
        "",
        f"Coverage: {coverage['selected']} selected; done control {coverage['control_done']}, "
        f"candidate {coverage['candidate_done']}; compared {coverage['shared']}.",
        "",
    ]
    if coverage["only_control"] or coverage["only_candidate"]:
        lines += [
            "Finished in one arm only: "
            f"control-only {', '.join(coverage['only_control']) or 'none'}; "
            f"candidate-only {', '.join(coverage['only_candidate']) or 'none'}.",
            "",
        ]
    lines += [
        "| Arm | Resolved | Timeouts | L4 s median / p90 | Tool calls median | Output tokens median | Summaries median |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("control", "candidate"):
        m = result[name]
        lines.append(
            f"| {name} | {m['resolved']} | {m['timeouts']} | {m['l4_seconds']['median']:.1f} / {m['l4_seconds']['p90']:.1f} "
            f"| {m['tool_calls']['median']:.0f} | {m['output_tokens']['median']:.0f} | {m['summaries']['median']:.0f} |"
        )
    lines += [
        "",
        "Gained: " + (", ".join(pair["gained"]) or "none"),
        "",
        "Lost: " + (", ".join(pair["lost"]) or "none"),
        "",
    ]
    return "\n".join(lines)
