import json
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.cli import main
from gemma4_agent.traces.jobs import write_status
from gemma4_agent.traces.tasks import write_tasks
from gemma4_agent.traces.teacher import cluster_interval, render_teacher, teacher_report
from gemma4_agent.training import compare as training_compare
from tests.traces.conftest import build_task


def run(
    resolved: bool,
    *,
    l4: float = 100.0,
    tools: int = 10,
    tokens: int = 1000,
    error: str | None = None,
    state: str = "rollout_done",
) -> dict[str, Any]:
    return {
        "status": state,
        "resolved": resolved,
        "cost": {"l4_seconds": l4, "tool_calls": tools, "output_tokens": tokens},
        "phase1": {"error": error},
    }


def student_runs(*outcomes: bool) -> dict[str, dict[str, Any]]:
    return {f"u{index}": run(outcome) for index, outcome in enumerate(outcomes, start=1)}


def campaign(path: Path, repos: dict[str, str], runs: dict[str, dict[str, dict[str, Any]]]) -> Path:
    """A campaign whose tasks live in the given repositories and have the given rollout statuses."""
    path.mkdir(parents=True)
    write_tasks(
        path / "tasks.jsonl",
        [build_task(instance_id=name, repo=repo) for name, repo in repos.items()],
    )
    for task_id, samples in runs.items():
        for sample, status in samples.items():
            write_status(path / "jobs/rollout" / task_id / sample, status)
    return path


REPOS = {"t1": "org/a", "t2": "org/a", "t3": "org/b", "t4": "org/c"}
BOUNDED_SOLVED = run(True, l4=9999, tools=999, tokens=99999)
BOUNDED_FAILED = run(False, l4=9999, tools=999, tokens=99999, state="rollout_error")


def fake_campaigns(tmp_path: Path) -> tuple[Path, Path]:
    """Four tasks in three repositories; the student ran four unbounded samples on each."""
    teacher = campaign(
        tmp_path / "teacher",
        REPOS,
        {
            "t1": {"u1": run(True)},  # solves what the student never does
            "t2": {"u1": run(False)},  # fails what the student always solves
            "t3": {"u1": run(True)},
            "t4": {"u1": run(False)},  # neither solves it
        },
    )
    student = campaign(
        tmp_path / "student",
        REPOS,
        {
            # The bounded runs, finished or not, are not unbounded samples.
            "t1": {**student_runs(False, False, False, False), "bounded": BOUNDED_SOLVED},
            "t2": {**student_runs(True, True, True, True), "bounded": BOUNDED_FAILED},
            "t3": {**student_runs(True, True, False, False), "bounded": BOUNDED_SOLVED},
            "t4": {**student_runs(False, False, False, False), "bounded": BOUNDED_FAILED},
        },
    )
    return teacher, student


def test_the_report_counts_every_comparison(tmp_path: Path) -> None:
    result = teacher_report(*fake_campaigns(tmp_path))
    assert result["tasks"] == 4
    assert result["per_task"] == {
        "t1": {"teacher": True, "k": 0, "n": 4},
        "t2": {"teacher": False, "k": 4, "n": 4},
        "t3": {"teacher": True, "k": 2, "n": 4},
        "t4": {"teacher": False, "k": 0, "n": 4},
    }
    assert result["teacher_pass1"] == 0.5
    assert result["student_pass1"] == 0.375
    assert result["student_pass_at_n"] == 0.5
    assert result["student_never"] == 2
    assert result["student_never_ids"] == ["t1", "t4"]
    assert result["teacher_on_student_never"] == 1
    assert result["teacher_on_student_never_ids"] == ["t1"]
    assert result["teacher_lost_student_always"] == 1
    assert result["teacher_lost_student_always_ids"] == ["t2"]
    assert (result["teacher_done"], result["student_done"], result["teacher_missing"]) == (4, 4, [])
    assert result["difference"] == 0.5
    assert result["student_cost"] == {
        "runs": 16,
        "timeouts": 0,
        "l4_seconds": {"count": 16, "median": 100.0, "p90": 100.0},
        "tool_calls": {"count": 16, "median": 10.0, "p90": 10.0},
        "output_tokens": {"count": 16, "median": 1000.0, "p90": 1000.0},
    }
    assert result["criteria"] == {
        "pass1_at_least_student_pass_at_n": True,
        "solves_15pct_of_student_never": True,
        "useful": True,
    }


def test_the_interval_resamples_whole_repositories_and_is_deterministic(tmp_path: Path) -> None:
    teacher, student = fake_campaigns(tmp_path)
    # The tasks of org/a differ by +1 and -1 and cancel, so only org/b (+0.5) moves the sum.
    interval = teacher_report(teacher, student)["interval"]
    assert tuple(interval) == (0.0, 1.5)
    assert teacher_report(teacher, student)["interval"] == interval
    assert teacher_report(teacher, student, replicates=10, seed=1)["interval"] != interval


@pytest.mark.parametrize(
    "effects",
    [
        # Repositories of different sizes: one effect per task, in task order.
        [[1, 1, 1], [-1], [0, 0], [1, -1, 1, 1]],
        [[-1, -1], [-1, 0, 0], [1], [0], [-1, -1, 1]],
        [[1], [1], [1], [-1], [0], [0], [1], [-1], [1, 1]],
        [[1, 1, 1, 1], [1, 1], [1], [0], [-1], [-1, -1], [0, 1], [1, 1, -1], [-1, 0, 1, 1]],
        [[0, 0, 0]],
    ],
)
@pytest.mark.parametrize("seed", [548, 7])
def test_the_interval_matches_the_training_comparison_on_integer_effects(
    effects: list[list[int]], seed: int
) -> None:
    control: dict[str, bool] = {}
    candidate: dict[str, bool] = {}
    repos: dict[str, str] = {}
    sizes: dict[str, float] = {}
    for repo, group in enumerate(effects):
        for position, effect in enumerate(group):
            task = f"t{repo}_{position}"
            repos[task] = f"r{repo}"
            control[task] = effect < 0
            candidate[task] = effect > 0
            sizes[task] = float(effect)
    expected = training_compare.cluster_interval(control, candidate, repos, 500, seed)
    assert cluster_interval(sizes, repos, 500, seed) == expected
    assert cluster_interval(sizes, repos, seed=seed) == training_compare.cluster_interval(
        control, candidate, repos, seed=seed
    )


def test_the_interval_sums_fractions_without_rounding_noise() -> None:
    effects = {f"t{index}": 0.1 for index in range(10)}
    assert cluster_interval(effects, dict.fromkeys(effects, "org/a")) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("teacher_outcomes", "pass1", "solves", "useful"),
    [
        ((True, True, True, False), True, True, True),
        ((True, False, False, False), False, True, False),  # fewer than the student's pass@n
        (
            (False, True, True, False),
            True,
            False,
            False,
        ),  # none of the tasks the student never solves
        ((False, False, False, False), False, False, False),
    ],
)
def test_the_registered_criteria_are_checked_separately(
    tmp_path: Path,
    teacher_outcomes: tuple[bool, ...],
    pass1: bool,
    solves: bool,
    useful: bool,
) -> None:
    repos = {f"t{index}": f"org/r{index}" for index in range(1, 5)}
    # The student solves t2 and t3 in at least one run and never solves t1 and t4.
    student = campaign(
        tmp_path / "student",
        repos,
        {
            "t1": student_runs(False, False),
            "t2": student_runs(True, False),
            "t3": student_runs(False, True),
            "t4": student_runs(False, False),
        },
    )
    teacher = campaign(
        tmp_path / "teacher",
        repos,
        {f"t{index}": {"u1": run(outcome)} for index, outcome in enumerate(teacher_outcomes, 1)},
    )
    assert teacher_report(teacher, student)["criteria"] == {
        "pass1_at_least_student_pass_at_n": pass1,
        "solves_15pct_of_student_never": solves,
        "useful": useful,
    }


def test_the_solved_share_rounds_up_to_whole_tasks(tmp_path: Path) -> None:
    repos = {f"t{index}": f"org/r{index}" for index in range(8)}
    student = campaign(tmp_path / "student", repos, {name: student_runs(False) for name in repos})
    teacher = campaign(
        tmp_path / "teacher", repos, {name: {"u1": run(name == "t0")} for name in repos}
    )
    result = teacher_report(teacher, student)
    # 15% of the 8 tasks the student never solves is 1.2, so two are required; the teacher solved one.
    assert (result["student_never"], result["teacher_on_student_never"]) == (8, 1)
    assert result["required_on_student_never"] == 2
    assert result["criteria"]["solves_15pct_of_student_never"] is False


def test_tasks_without_a_finished_run_on_either_side_are_left_out(tmp_path: Path) -> None:
    repos = {f"t{index}": f"org/r{index}" for index in range(1, 8)}
    teacher = campaign(
        tmp_path / "teacher",
        repos,
        {
            "t1": {"u1": run(True)},
            "t2": {},  # no teacher run at all
            "t3": {"u1": run(True, state="rollout_error"), "u1.attempt1": run(True)},
            "t4": {"u1": run(True)},  # the student's u3 failed
            "t5": {"u1": run(False)},  # the student ran two samples only
            "t6": {"u1": run(True)},  # the student never ran it
            "t7": {"u1": run(True)},
        },
    )
    student = campaign(
        tmp_path / "student",
        repos,
        {
            "t1": {
                **student_runs(True, False, False, False),
                "u1.attempt1": run(False),
                "bounded": BOUNDED_SOLVED,
            },
            "t2": student_runs(True, True),
            "t3": student_runs(True, True),
            "t4": {**student_runs(True, True, True, True), "u3": run(True, state="rollout_error")},
            "t5": {**student_runs(False, True), "bounded": BOUNDED_SOLVED},
            "t7": {**student_runs(True, True), "u3": run(False, state="rollout_error")},
        },
    )
    result = teacher_report(teacher, student)
    assert result["teacher_missing"] == ["t2", "t3"]
    assert result["teacher_done"] == 5
    assert result["student_done"] == 4  # t1, t2, t3 and t5
    assert result["tasks"] == 2
    assert result["per_task"] == {
        "t1": {"teacher": True, "k": 1, "n": 4},
        "t5": {"teacher": False, "k": 1, "n": 2},
    }
    assert result["student_pass1"] == (0.25 + 0.5) / 2
    assert result["student_cost"]["runs"] == 6


def test_the_cost_of_each_arm_covers_the_compared_runs(tmp_path: Path) -> None:
    repos = {"t1": "org/a", "t2": "org/b", "t3": "org/c"}
    teacher = campaign(
        tmp_path / "teacher",
        repos,
        {
            "t1": {"u1": run(True, l4=10, tools=5, tokens=100)},
            "t2": {
                "u1": run(
                    False,
                    l4=30,
                    tools=15,
                    tokens=300,
                    error="Agent Exceeded Session Timeout (30.0 min)",
                )
            },
        },
    )
    student = campaign(
        tmp_path / "student",
        repos,
        {
            "t1": {
                "u1": run(True, l4=20, tools=1, tokens=10),
                "u2": run(False, l4=40, tools=2, tokens=20, error="TimeoutError: Runtime ..."),
                "bounded": BOUNDED_SOLVED,
            },
            "t2": {
                "u1": run(False, l4=60, tools=3, tokens=30, error="Agent exceeded session timeout"),
                "u2": run(False, l4=80, tools=4, tokens=40),
                "bounded": BOUNDED_FAILED,
            },
            "t3": {"u1": run(True, l4=9999, tools=999, tokens=99999)},
        },
    )
    result = teacher_report(teacher, student)
    assert result["teacher_cost"] == {
        "runs": 2,
        "timeouts": 1,
        "l4_seconds": {"count": 2, "median": 20.0, "p90": 30},
        "tool_calls": {"count": 2, "median": 10.0, "p90": 15},
        "output_tokens": {"count": 2, "median": 200.0, "p90": 300},
    }
    assert result["student_cost"] == {
        "runs": 4,
        "timeouts": 1,
        "l4_seconds": {"count": 4, "median": 50.0, "p90": 80},
        "tool_calls": {"count": 4, "median": 2.5, "p90": 4},
        "output_tokens": {"count": 4, "median": 25.0, "p90": 40},
    }


def test_costs_and_errors_missing_from_a_status_count_as_zero_and_none(tmp_path: Path) -> None:
    repos = {"t1": "org/a"}
    bare = {"status": "rollout_done", "resolved": True, "cost": {"l4_seconds": 7.0}}
    teacher = campaign(tmp_path / "teacher", repos, {"t1": {"u1": bare}})
    student = campaign(tmp_path / "student", repos, {"t1": {"u1": {**bare, "cost": {}}}})
    result = teacher_report(teacher, student)
    assert result["teacher_cost"] == {
        "runs": 1,
        "timeouts": 0,
        "l4_seconds": {"count": 1, "median": 7.0, "p90": 7.0},
        "tool_calls": {"count": 1, "median": 0.0, "p90": 0.0},
        "output_tokens": {"count": 1, "median": 0.0, "p90": 0.0},
    }
    assert result["student_cost"]["l4_seconds"] == {"count": 1, "median": 0.0, "p90": 0.0}


def test_the_report_states_the_comparison(tmp_path: Path) -> None:
    text = render_teacher(teacher_report(*fake_campaigns(tmp_path)))
    assert text.startswith("# Teacher comparison")
    assert "Tasks: 4; teacher pass@1 0.500, student pass@1 0.375, student pass@n 0.500" in text
    assert "95% repository-cluster interval +0.00 to +1.50" in text
    assert "is +0.50 solved tasks" in text
    assert "- pass1_at_least_student_pass_at_n: yes (teacher 0.500, student pass@n 0.500)" in text
    assert "- solves_15pct_of_student_never: yes (teacher solved 1 of 2, needs 1)" in text
    assert "- useful: yes" in text
    assert "| teacher | 4 |" in text
    assert "| student | 16 |" in text
    assert "Teacher solved, student never: t1" in text
    assert "Teacher failed, student always solved: t2" in text
    assert "Student never solved: t1, t4" in text
    assert "Teacher without a finished run: none" in text


def test_the_report_says_when_the_teacher_is_not_useful(tmp_path: Path) -> None:
    teacher, student = fake_campaigns(tmp_path)
    write_status(teacher / "jobs/rollout/t1/u1", run(False))
    write_status(teacher / "jobs/rollout/t3/u1", run(False))
    write_status(teacher / "jobs/rollout/t2/u1", run(False, state="rollout_error"))
    text = render_teacher(teacher_report(teacher, student))
    assert "- useful: no" in text
    assert "(teacher solved 0 of 2, needs 1)" in text
    assert "Teacher solved, student never: none" in text
    assert "Teacher without a finished run: t2" in text


def test_compare_teacher_writes_the_metrics_and_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    teacher, student = fake_campaigns(tmp_path)
    output = tmp_path / "out"
    main(
        [
            "compare-teacher",
            "--teacher",
            str(teacher),
            "--student",
            str(student),
            "--output",
            str(output),
        ]
    )
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["tasks"] == 4
    assert metrics["criteria"]["useful"] is True
    assert metrics["interval"] == [0.0, 1.5]
    text = (output / "report.md").read_text()
    assert text == render_teacher(teacher_report(teacher, student))
    assert text in capsys.readouterr().out


def test_compare_teacher_stops_when_no_task_is_comparable(tmp_path: Path) -> None:
    teacher = campaign(tmp_path / "teacher", REPOS, {"t1": {"u1": run(True)}})
    student = campaign(tmp_path / "student", REPOS, {"t2": student_runs(True)})
    with pytest.raises(SystemExit, match="no task is comparable"):
        main(
            [
                "compare-teacher",
                "--teacher",
                str(teacher),
                "--student",
                str(student),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()
