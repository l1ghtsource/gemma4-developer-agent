import copy
from typing import Any

import pytest

from gemma4_agent.evaluation.repeated import summarize_repeated


@pytest.fixture
def rows() -> list[dict[str, Any]]:
    return [
        {
            "arm": arm,
            "instance_id": iid,
            "replicate": r,
            "repo": "owner/repo" if iid == "a" else "other/repo",
            "base_commit": "abc",
            "resolved": arm == "rft_rl",
        }
        for arm in ("base", "rft_rl")
        for iid in ("a", "b")
        for r in range(5)
    ]


def test_known_complete_difference_and_intervals(rows):
    result = summarize_repeated(rows, ["a", "b"], bootstrap_replicates=100)
    assert result["n_tasks"] == 2
    assert result["n_observations"] == 20
    assert result["arms"]["base"]["interval_95"] == [0.0, 0.0]
    assert result["difference_rft_rl_minus_base"] == {
        "mean_pass_at_1": 1.0,
        "interval_95": [1.0, 1.0],
    }


def test_repeated_success_is_not_any_success_oracle(rows):
    for row in rows:
        row["resolved"] = row["arm"] == "rft_rl" and row["replicate"] == 0
    result = summarize_repeated(rows, ["a", "b"], bootstrap_replicates=100)
    assert result["arms"]["rft_rl"]["mean_pass_at_1"] == 0.2
    assert result["arms"]["rft_rl"]["passes_by_replicate"] == [2, 0, 0, 0, 0]
    assert result == summarize_repeated(rows, ["a", "b"], bootstrap_replicates=100)


@pytest.mark.parametrize("change", ["missing", "duplicate", "metadata", "boolean", "extra"])
def test_invalid_or_incomplete_observations_refused(rows, change):
    data = copy.deepcopy(rows)
    if change == "missing":
        data.pop()
    elif change == "duplicate":
        data.append(data[0])
    elif change == "metadata":
        data[0]["base_commit"] = "changed"
    elif change == "boolean":
        data[0]["resolved"] = "false"
    else:
        data[0]["replicate"] = 5
    with pytest.raises(ValueError, match=r"Incomplete|Unexpected|metadata|boolean"):
        summarize_repeated(data, ["a", "b"], bootstrap_replicates=100)


def test_arm_randomness_is_not_artificially_paired(rows):
    for row in rows:
        row["resolved"] = row["replicate"] < 2
    result = summarize_repeated(rows, ["a", "b"], bootstrap_replicates=500)
    low, high = result["difference_rft_rl_minus_base"]["interval_95"]
    assert result["difference_rft_rl_minus_base"]["mean_pass_at_1"] == 0
    assert low < 0 < high
