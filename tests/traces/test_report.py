import pytest

from gemma4_agent.traces.report import (
    distribution,
    funnel,
    headroom,
    render_markdown,
    scale_decision,
)


def test_funnel_counts_statuses() -> None:
    assert funnel(["accepted", "not_fit", "accepted"]) == {"accepted": 2, "not_fit": 1}


def test_headroom_compares_bounded_with_unbounded() -> None:
    head = headroom({"a": True, "b": False}, {"a": [True, False], "b": [False, True]})
    assert head == {
        "tasks": 2,
        "bounded_solve_rate": 0.5,
        "unbounded_pass_at_1": 0.5,
        "unbounded_pass_at_k": 1.0,
    }
    assert headroom({}, {})["tasks"] == 0


def test_distribution_reports_median_and_p90() -> None:
    assert distribution([float(v) for v in range(1, 11)]) == {
        "count": 10,
        "median": 5.5,
        "p90": 9.0,
    }
    assert distribution([]) == {"count": 0, "median": 0.0, "p90": 0.0}


@pytest.mark.parametrize(
    ("bounded", "pass_k", "accepted", "solvable", "scale"),
    [
        (0.30, 0.40, 30, 100, True),
        (0.35, 0.40, 30, 100, False),
        (0.30, 0.45, 29, 100, False),
        (0.3, 0.5, 0, 0, False),
    ],
)
def test_scale_decision(
    bounded: float, pass_k: float, accepted: int, solvable: int, scale: bool
) -> None:
    head = {"bounded_solve_rate": bounded, "unbounded_pass_at_k": pass_k}
    assert scale_decision(head, accepted, solvable) is scale


def test_render_markdown_has_every_section() -> None:
    text = render_markdown(
        {
            "selection": {"input": 3, "eligible": 2, "selected": 2, "excluded_repository": 1},
            "funnel": {"accepted": 1},
            "headroom": {
                "tasks": 1,
                "bounded_solve_rate": 0.0,
                "unbounded_pass_at_1": 1.0,
                "unbounded_pass_at_k": 1.0,
            },
            "costs": {
                "l4_seconds": {"bounded": distribution([1.0])},
                "tool_calls": {"bounded": distribution([1.0])},
                "output_tokens": {"bounded": distribution([1.0])},
            },
            "levels": {"L1": 1},
            "compaction": {
                "accepted_compacted": 1,
                "summarization_requests": 2,
                "agent_rows": 3,
                "summary_rows": 2,
            },
            "examples": [
                {
                    "task_id": "r__r-0",
                    "level": "L1",
                    "before": {
                        "l4_seconds": 400.0,
                        "tool_calls": 30,
                        "turns": 31,
                        "output_tokens": 9000,
                        "tools": ["read_file", "run_command", "edit_file"],
                    },
                    "after": {
                        "l4_seconds": 250.0,
                        "tool_calls": 12,
                        "turns": 13,
                        "output_tokens": 5000,
                        "tools": ["read_file", "edit_file"],
                    },
                }
            ],
            "accepted": 1,
            "solvable": 1,
            "scale": True,
            "unbounded_samples": 4,
        }
    )
    for heading in (
        "## Selection funnel",
        "## Execution funnel",
        "## Headroom",
        "## Cost",
        "## Compression levels",
        "## Compaction",
        "## Examples",
        "## Scale decision",
        "### r__r-0 (L1)",
    ):
        assert heading in text
    assert "Before: read_file → run_command → edit_file" in text
    assert "| bounded_solve_rate | 0.000 |" in text
    assert "| unbounded_pass_at_1 | 1.000 |" in text
    assert "| unbounded_samples | 4 |" in text
    assert "| summary_rows | 2 |" in text


def test_render_markdown_cuts_long_tool_lists_and_handles_no_examples() -> None:
    long_tools = [f"t{i}" for i in range(45)]
    text = render_markdown(
        {
            "selection": {"input": 1},
            "funnel": {"accepted": 1},
            "headroom": {
                "tasks": 1,
                "bounded_solve_rate": 0.5,
                "unbounded_pass_at_1": 0.5,
                "unbounded_pass_at_k": 1.0,
            },
            "costs": {"l4_seconds": {"bounded": distribution([1.0])}},
            "levels": {"L1": 1},
            "compaction": {
                "accepted_compacted": 0,
                "summarization_requests": 0,
                "agent_rows": 1,
                "summary_rows": 0,
            },
            "examples": [
                {
                    "task_id": "t1",
                    "level": "L1",
                    "before": {
                        "l4_seconds": 100.0,
                        "tool_calls": 10,
                        "turns": 10,
                        "output_tokens": 1000,
                        "tools": long_tools,
                    },
                    "after": {
                        "l4_seconds": 50.0,
                        "tool_calls": 5,
                        "turns": 5,
                        "output_tokens": 500,
                        "tools": long_tools[:5],
                    },
                }
            ],
            "accepted": 1,
            "solvable": 1,
            "scale": True,
            "unbounded_samples": 4,
        }
    )
    assert (
        "Before: t0 → t1 → t2 → t3 → t4 → t5 → t6 → t7 → t8 → t9 → t10 → t11 → t12 → t13 → t14 → t15 → t16 → t17 → t18 → t19 → t20 → t21 → t22 → t23 → t24 → t25 → t26 → t27 → t28 → t29 → t30 → t31 → t32 → t33 → t34 → t35 → t36 → t37 → t38 → t39 → …"
        in text
    )
    assert "t40" not in text

    text_no_examples = render_markdown(
        {
            "selection": {"input": 1},
            "funnel": {"accepted": 0},
            "headroom": {
                "tasks": 0,
                "bounded_solve_rate": 0.0,
                "unbounded_pass_at_1": 0.0,
                "unbounded_pass_at_k": 0.0,
            },
            "costs": {"l4_seconds": {"bounded": distribution([])}},
            "levels": {"native": 2},
            "compaction": {
                "accepted_compacted": 0,
                "summarization_requests": 0,
                "agent_rows": 0,
                "summary_rows": 0,
            },
            "examples": [],
            "accepted": 0,
            "solvable": 0,
            "scale": False,
            "unbounded_samples": None,
        }
    )
    assert "No compressed trajectories accepted (native: 2)." in text_no_examples


HINTED = {
    "tasks": 128,
    "valid_hints": {"h1": 100, "h2": 90, "h3": 80},
    "skipped_levels": {"h1": 28, "h2": 38, "h3": 48},
    "resolved": {"h1": 12, "h2": 15, "h3": 20},
    "accepted": 7,
    "accepted_by_level": {"h1": 2, "h2": 2, "h3": 3},
    "leakage_rejected_attempts": 30,
    "leakage_rejected_tasks": 11,
    "accepted_rows": {"h1": 3, "h2": 2, "h3": 4},
}


def minimal_report(**extra: object) -> dict[str, object]:
    return {
        "selection": {"input": 1},
        "funnel": {"accepted": 1},
        "headroom": {
            "tasks": 0,
            "bounded_solve_rate": 0.0,
            "unbounded_pass_at_1": 0.0,
            "unbounded_pass_at_k": 0.0,
        },
        "costs": {"l4_seconds": {"bounded": distribution([])}},
        "levels": {},
        "compaction": {
            "accepted_compacted": 0,
            "summarization_requests": 0,
            "agent_rows": 0,
            "summary_rows": 0,
        },
        "examples": [],
        "accepted": 0,
        "solvable": 0,
        "scale": False,
        "unbounded_samples": None,
        **extra,
    }


def test_render_markdown_adds_the_hinted_funnel() -> None:
    text = render_markdown(minimal_report(hinted=HINTED))
    section = text.split("## Hinted funnel")[1]
    assert "| tasks with hints | 128 |" in section
    assert "| accepted after replay | 7 |" in section
    assert "| leakage rejected attempts | 30 |" in section
    assert "| tasks with a leakage rejection | 11 |" in section
    assert "| h1 | 100 | 28 | 12 | 2 | 3 |" in section
    assert "| h3 | 80 | 48 | 20 | 3 | 4 |" in section


@pytest.mark.parametrize("extra", [{}, {"hinted": None}])
def test_render_markdown_has_no_hinted_funnel_without_hints(extra: dict[str, object]) -> None:
    assert "Hinted funnel" not in render_markdown(minimal_report(**extra))
