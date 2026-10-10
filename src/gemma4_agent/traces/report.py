import math
import statistics
from collections import Counter
from typing import Any


def funnel(statuses: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(statuses).items()))


def headroom(bounded: dict[str, bool], unbounded: dict[str, list[bool]]) -> dict[str, float]:
    ids = sorted(set(bounded) & set(unbounded))
    if not ids:
        return {
            "tasks": 0,
            "bounded_solve_rate": 0.0,
            "unbounded_pass_at_1": 0.0,
            "unbounded_pass_at_k": 0.0,
        }
    count = len(ids)
    return {
        "tasks": count,
        "bounded_solve_rate": sum(bounded[i] for i in ids) / count,
        "unbounded_pass_at_1": sum(
            sum(unbounded[i]) / len(unbounded[i]) for i in ids if unbounded[i]
        )
        / count,
        "unbounded_pass_at_k": sum(any(unbounded[i]) for i in ids) / count,
    }


def distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "median": 0.0, "p90": 0.0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "median": statistics.median(ordered),
        "p90": ordered[math.ceil(0.9 * len(ordered)) - 1],
    }


def scale_decision(head: dict[str, float], accepted: int, solvable: int) -> bool:
    gap = head["unbounded_pass_at_k"] - head["bounded_solve_rate"]
    return solvable > 0 and gap >= 0.10 - 1e-9 and accepted >= 0.30 * solvable


def _table(rows: dict[str, Any]) -> list[str]:
    return [
        "| Key | Value |",
        "|---|---:|",
        *(f"| {key} | {value} |" for key, value in rows.items()),
    ]


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Compact traces pilot report", "", "## Funnel", "", *_table(report["funnel"])]
    lines += ["", "## Headroom", "", *_table(report["headroom"])]
    lines += [
        "",
        "## Cost",
        "",
        "| Set | Count | Median L4 s | p90 L4 s |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {name} | {row['count']} | {row['median']:.1f} | {row['p90']:.1f} |"
        for name, row in report["costs"].items()
    ]
    lines += ["", "## Compression levels", "", *_table(report["levels"])]
    lines += [
        "",
        "## Scale decision",
        "",
        f"Accepted {report['accepted']} of {report['solvable']} tasks with any success; "
        f"scale: {'yes' if report['scale'] else 'no'}.",
        "",
    ]
    return "\n".join(lines)
