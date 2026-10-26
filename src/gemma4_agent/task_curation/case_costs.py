from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gemma4_agent.task_curation.costs import saved_cost


def saved_case_costs(
    cases: Mapping[str, Path], *, request_bounds: Mapping[str, tuple[int, int]]
) -> dict[str, Any]:
    """Account explicit single-task roots without silently accepting a suite root."""
    if not cases or set(cases) != set(request_bounds):
        raise ValueError("Declare nonempty cases with exactly matching request bounds")
    roots = {name: path.resolve(strict=True) for name, path in cases.items()}
    for name, root in roots.items():
        lower, upper = request_bounds[name]
        if not name or type(lower) is not int or type(upper) is not int or not 1 <= lower <= upper:
            raise ValueError("Each named case requires positive ordered integer request bounds")
        if not root.is_dir():
            raise ValueError("Each case must be a single-task directory")
        for other_name, other in roots.items():
            if name != other_name and (root == other or root in other.parents):
                raise ValueError("Case roots must be distinct and non-overlapping")
        for pattern in ("requests.jsonl.gz", "provider.jsonl.gz"):
            for journal in root.rglob(pattern):
                if journal.parent.parent != root:
                    raise ValueError(f"Journal outside the declared single-task depth: {journal}")
    per_case = {name: saved_cost(root) for name, root in roots.items()}
    counters = (
        "requests",
        "responses",
        "known_costed",
        "unknown",
        "uncosted",
        "non_success",
        "prompt_tokens",
        "completion_tokens",
        "reported_reasoning_tokens_included_in_completion",
    )
    total = {key: sum(cost[key] for cost in per_case.values()) for key in counters}
    identifiers = [identifier for cost in per_case.values() for identifier in cost["response_ids"]]
    valid_ids = [
        identifier for identifier in identifiers if isinstance(identifier, str) and identifier
    ]
    errors = [
        {"case": name, **error}
        for name, cost in per_case.items()
        for error in cost["journal_errors"]
    ]
    bounds_passed = all(
        request_bounds[name][0] <= cost["requests"] <= request_bounds[name][1]
        for name, cost in per_case.items()
    )
    duplicates = len(valid_ids) - len(set(valid_ids))
    cost_complete = all(cost["cost_complete"] for cost in per_case.values())
    return {
        **total,
        "cases": per_case,
        "case_roots": {name: str(root) for name, root in roots.items()},
        "request_bounds": {name: list(bounds) for name, bounds in request_bounds.items()},
        "request_bounds_passed": bounds_passed,
        "response_ids": identifiers,
        "duplicate_ids": duplicates,
        "missing_response_ids": len(identifiers) - len(valid_ids),
        "journal_errors": errors,
        "cost_complete": cost_complete,
        "control_accounting_passed": (
            cost_complete
            and bounds_passed
            and duplicates == 0
            and len(identifiers) == len(valid_ids)
            and total["non_success"] == 0
        ),
    }
