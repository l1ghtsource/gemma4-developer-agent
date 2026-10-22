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
        *(
            f"| {key} | {value:.3f} |" if isinstance(value, float) else f"| {key} | {value} |"
            for key, value in rows.items()
        ),
    ]


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Compact traces pilot report", ""]
    lines += ["## Selection funnel", "", *_table(report["selection"])]
    lines += ["", "## Execution funnel", "", *_table(report["funnel"])]
    headroom_rows = {**report["headroom"], "unbounded_samples": report["unbounded_samples"]}
    lines += ["", "## Headroom", "", *_table(headroom_rows)]
    lines += [
        "",
        "## Cost",
        "",
        "| Metric | Set | Count | Median | p90 |",
        "|---|---|---:|---:|---:|",
    ]
    for metric, sets in report["costs"].items():
        for set_name, row in sets.items():
            lines.append(
                f"| {metric} | {set_name} | {row['count']} | {row['median']:.1f} | "
                f"{row['p90']:.1f} |"
            )
    lines += ["", "## Compression levels", "", *_table(report["levels"])]
    lines += ["", "## Compaction", "", *_table(report["compaction"])]
    if report["examples"]:
        lines += ["", "## Examples"]
        for example in report["examples"]:
            lines += [
                "",
                f"### {example['task_id']} ({example['level']})",
                "",
                "| | L4 s | Tool calls | Turns | Output tokens |",
                "|---|---:|---:|---:|---:|",
                f"| before | {example['before']['l4_seconds']:.1f} | "
                f"{example['before']['tool_calls']} | {example['before']['turns']} | "
                f"{example['before']['output_tokens']} |",
                f"| after | {example['after']['l4_seconds']:.1f} | "
                f"{example['after']['tool_calls']} | {example['after']['turns']} | "
                f"{example['after']['output_tokens']} |",
            ]
            before_tools = example["before"]["tools"][:40]
            after_tools = example["after"]["tools"][:40]
            before_str = " → ".join(before_tools)
            if len(example["before"]["tools"]) > 40:
                before_str += " → …"
            after_str = " → ".join(after_tools)
            if len(example["after"]["tools"]) > 40:
                after_str += " → …"
            lines += ["", f"Before: {before_str}", "", f"After: {after_str}"]
    else:
        native = report["levels"].get("native", 0)
        lines += ["", "## Examples", "", f"No compressed trajectories accepted (native: {native})."]
    lines += [
        "",
        "## Scale decision",
        "",
        f"Accepted {report['accepted']} of {report['solvable']} tasks with any success; "
        f"scale: {'yes' if report['scale'] else 'no'}.",
        "",
    ]
    if report.get("hinted"):
        lines += _hinted_section(report["hinted"])
    return "\n".join(lines)


def _hinted_section(hinted: dict[str, Any]) -> list[str]:
    lines = ["## Hinted funnel", ""]
    lines += _table(
        {
            "tasks with hints": hinted["tasks"],
            "accepted after replay": hinted["accepted"],
            "leakage rejected attempts": hinted["leakage_rejected_attempts"],
            "tasks with a leakage rejection": hinted["leakage_rejected_tasks"],
        }
    )
    lines += [
        "",
        "| Level | Valid hints | Skipped | Tasks resolved | Accepted | Accepted rows |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for level, valid in hinted["valid_hints"].items():
        lines.append(
            f"| {level} | {valid} | {hinted['skipped_levels'][level]} | "
            f"{hinted['resolved'][level]} | {hinted['accepted_by_level'][level]} | "
            f"{hinted['accepted_rows'][level]} |"
        )
    return [*lines, ""]
