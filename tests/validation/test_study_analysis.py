import pytest

from gemma4_agent.evaluation.study_analysis import paired_results


def test_paired_gain_preserves_losses_and_failed_tasks() -> None:
    original = {
        "a": {"repo": "one/repo", "resolved": True},
        "b": {"repo": "one/repo", "resolved": False},
        "c": {"repo": "two/repo", "resolved": False},
        "d": {"repo": "three/repo", "resolved": False},
    }
    changed = {k: dict(v) for k, v in original.items()}
    changed["a"]["resolved"] = False
    changed["b"]["resolved"] = True
    changed["c"]["resolved"] = True
    result = paired_results(changed, original, bootstrap_replicates=100)
    assert result["gained"] == ["b", "c"]
    assert result["lost"] == ["a"]
    assert result["net_passes"] == 1
    assert result["n"] == 4
    assert result["task_rate_difference"] == 0.25
    assert result["repo_macro_difference"] == pytest.approx(1 / 3)


def test_paired_comparison_rejects_a_favorable_subset() -> None:
    with pytest.raises(ValueError, match="exact same task IDs"):
        paired_results({"a": {"repo": "one", "resolved": True}}, {})


@pytest.mark.parametrize("replicates", [0, 1])
def test_empty_or_unmeasurable_pairing_is_rejected(replicates: int) -> None:
    with pytest.raises(ValueError, match="requires observations"):
        paired_results({}, {}, bootstrap_replicates=replicates)
