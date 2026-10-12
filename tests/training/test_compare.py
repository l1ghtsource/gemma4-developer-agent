from dataclasses import asdict
from pathlib import Path

from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.jobs import write_status
from gemma4_agent.traces.tasks import write_tasks
from gemma4_agent.training.compare import (
    arm_metrics,
    cluster_interval,
    decision,
    load_arm,
    paired,
    report,
)
from tests.traces.conftest import build_task


def test_paired_counts_gains_and_losses_on_shared_tasks() -> None:
    result = paired({"a": True, "b": False, "c": False}, {"a": True, "b": True, "d": True})
    assert result == {
        "tasks": 2,
        "control_resolved": 1,
        "candidate_resolved": 2,
        "gained": ["b"],
        "lost": [],
        "net": 1,
    }


def test_cluster_interval_is_deterministic_and_covers_the_effect() -> None:
    control = {f"t{i}": False for i in range(40)}
    candidate = {f"t{i}": i < 20 for i in range(40)}
    repos = {f"t{i}": f"r{i % 10}" for i in range(40)}
    low, high = cluster_interval(control, candidate, repos)
    assert (low, high) == cluster_interval(control, candidate, repos)
    assert 0 < low <= 20 <= high


def test_decision_thresholds_scale_with_the_task_count() -> None:
    assert decision(8, 160, (1.0, 15.0)) == "signal"
    assert decision(8, 160, (-1.0, 15.0)) == "no_effect"
    assert decision(-8, 160, (-15.0, -1.0)) == "hurts"
    assert decision(3, 160, (0.5, 6.0)) == "no_effect"


def test_arm_metrics_summarize_costs_and_timeouts() -> None:
    cost = asdict(trace_cost([(1000, 100), (900, 50)], 3, 5.0, summaries=1))
    statuses = [
        {"resolved": True, "cost": cost, "phase1": {"error": None}},
        {
            "resolved": False,
            "cost": cost,
            "phase1": {"error": "Agent exceeded session timeout (6.0 min)"},
        },
    ]
    metrics = arm_metrics(statuses)
    assert (metrics["resolved"], metrics["timeouts"], metrics["tasks"]) == (1, 1, 2)
    assert metrics["summaries"]["median"] == 1


def test_report_reads_two_campaigns(tmp_path: Path) -> None:
    for name, outcome in (("control", False), ("candidate", True)):
        campaign = tmp_path / name
        campaign.mkdir()
        write_tasks(campaign / "tasks.jsonl", [build_task()])
        cost = asdict(trace_cost([(1000, 100)], 1, 1.0))
        write_status(
            campaign / "jobs/rollout" / build_task().instance_id / "bounded",
            {
                "status": "rollout_done",
                "resolved": outcome,
                "cost": cost,
                "phase1": {"error": None},
            },
        )
    result = report(tmp_path / "control", tmp_path / "candidate")
    assert result["paired"]["gained"] == [build_task().instance_id]
    assert load_arm(tmp_path / "control")[build_task().instance_id]["resolved"] is False
