import pytest

from gemma4_agent.evaluation.search_cohort import fixed_search_cohort


def test_fixed_subset_uses_identities_and_preserves_execution_order() -> None:
    ids = [f"external_{i}" for i in range(317)]
    selected = fixed_search_cohort(ids, 159, seed="cv2-search-half-v1")
    reversed_selected = fixed_search_cohort(ids[::-1], 159, seed="cv2-search-half-v1")
    assert len(selected) == len(set(selected)) == 159
    assert selected == list(reversed(reversed_selected))
    assert selected == [iid for iid in ids if iid in set(selected)]
    assert fixed_search_cohort(ids, 317, seed="cv2-search-half-v1") == ids
    assert fixed_search_cohort(ids, 159, seed="different") != selected


@pytest.mark.parametrize(
    ("ids", "size", "seed"),
    [
        ([], 1, "x"),
        (["a", "a"], 1, "x"),
        ([" a"], 1, "x"),
        ([""], 1, "x"),
        (["a"], 0, "x"),
        (["a"], 2, "x"),
        (["a"], 1, ""),
    ],
)
def test_invalid_cohort_cannot_silently_reselect(ids: list[str], size: int, seed: str) -> None:
    with pytest.raises(ValueError, match="unique nonempty"):
        fixed_search_cohort(ids, size, seed=seed)
