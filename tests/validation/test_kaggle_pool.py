import pytest

from gemma4_agent.evaluation.kaggle_pool import metrics


@pytest.fixture
def rows() -> list[dict]:
    return [
        {
            "instance_id": str(i),
            "repo": "owner/project",
            "resolved": i != 1,
            "outcome": "fail" if i == 1 else "pass",
            "phase1_l4_virtual_s": 250,
            "l4_clock_complete": True,
        }
        for i in range(3)
    ]


def test_fixed_denominator_includes_budget_suffix_and_all_failures(rows: list[dict]) -> None:
    result = metrics(rows, ["0", "1", "2"], 400)
    assert result["n_eval"] == 3
    assert result["resolve_rate_all"] == pytest.approx(2 / 3)
    assert result["resolve_rate_healthy"] is None
    budget = result["l4_virtual"]
    assert budget["completed_before_scaled_budget"] == 2
    assert budget["budget_prefix_resolve_rate_all"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("ids", [["0", "1"], ["0", "1", "2", "3"]])
def test_incomplete_or_unplanned_observations_cannot_be_promoted(
    rows: list[dict], ids: list[str]
) -> None:
    with pytest.raises(ValueError, match="observations"):
        metrics(rows, ids, 0)


def test_duplicate_results_cannot_overwrite_a_failure(rows: list[dict]) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        metrics([*rows, rows[0]], ["0", "1", "2"], 0)
