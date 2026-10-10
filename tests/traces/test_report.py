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
        }
    )
    for heading in (
        "## Selection funnel",
        "## Execution funnel",
        "## Headroom",
        "## Cost",
        "## Compression levels",
        "## Examples",
        "## Scale decision",
        "### r__r-0 (L1)",
    ):
        assert heading in text
    assert "Before: read_file → run_command → edit_file" in text
    assert "| bounded_solve_rate | 0.000 |" in text or "0.000" in text
