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
    render,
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


def test_cluster_interval_resamples_whole_repositories() -> None:
    effects = [3, 2, 1, 1, 0, 0, -1, -1]
    control: dict[str, bool] = {}
    candidate: dict[str, bool] = {}
    repos: dict[str, str] = {}
    for repo, effect in enumerate(effects):
        for position in range(3):
            task = f"t{repo}_{position}"
            repos[task] = f"r{repo}"
            control[task] = position < -effect
            candidate[task] = position < effect
    low, high = cluster_interval(control, candidate, repos)
    assert (low, high) == cluster_interval(control, candidate, repos)
    assert low < high
    assert (low, high) == (-2.0, 13.0)
    assert (low, high) != cluster_interval(control, candidate, repos, seed=549)
    assert -8 <= low <= high <= 24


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
        {
            "resolved": False,
            "cost": cost,
            "phase1": {"error": "TimeoutError: Runtime did not start within 60s"},
        },
        {
            "resolved": False,
            "cost": cost,
            "phase1": {"error": "Agent exceeded turns budget"},
        },
    ]
    metrics = arm_metrics(statuses)
    assert (metrics["resolved"], metrics["timeouts"], metrics["tasks"]) == (1, 1, 4)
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


def test_report_shows_tasks_finished_in_one_arm_only(tmp_path: Path) -> None:
    tasks = [
        build_task(instance_id=name, repo=f"org/{name}") for name in ("task-a", "task-b", "task-c")
    ]
    cost = asdict(trace_cost([(1000, 100)], 1, 1.0))
    done = {"status": "rollout_done", "resolved": True, "cost": cost, "phase1": {"error": None}}
    failed = {"status": "rollout_error", "resolved": False, "cost": cost, "phase1": {"error": "x"}}
    arms = {
        "control": {"task-a": done, "task-b": done},
        "candidate": {"task-a": done, "task-c": failed},
    }
    for name, statuses in arms.items():
        campaign = tmp_path / name
        campaign.mkdir(parents=True)
        write_tasks(campaign / "tasks.jsonl", tasks)
        for task_id, status in statuses.items():
            write_status(campaign / "jobs/rollout" / task_id / "bounded", status)
    result = report(tmp_path / "control", tmp_path / "candidate")
    assert result["coverage"] == {
        "selected": 3,
        "control_done": 2,
        "candidate_done": 1,
        "shared": 1,
        "only_control": ["task-b"],
        "only_candidate": [],
    }
    assert result["paired"]["tasks"] == 1
    text = render(result)
    assert "compared 1" in text
    assert "control-only task-b; candidate-only none" in text
    assert "Gained: none" in text
    assert "Lost: none" in text
