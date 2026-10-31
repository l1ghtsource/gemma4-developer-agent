from collections.abc import Sequence

import pytest

from gemma4_agent.training.on_policy import (
    Outcome,
    assert_training_isolation,
    outcome_advantages,
)


def attempts(rewards: Sequence[bool | None]) -> list[Outcome]:
    return [Outcome("task", str(i), "policy", reward) for i, reward in enumerate(rewards)]


def test_binary_rloo_uses_every_evaluated_attempt() -> None:
    result = outcome_advantages(attempts([True, False, False, False]), "policy")
    assert result == {"0": 1.0, "1": -1 / 3, "2": -1 / 3, "3": -1 / 3}
    assert sum(result.values()) == pytest.approx(0)


@pytest.mark.parametrize("rewards", [[True] * 4, [False] * 4, [True, False]])
def test_no_signal_or_insufficient_group_is_not_training_data(rewards: list[bool]) -> None:
    assert outcome_advantages(attempts(rewards), "policy") == {}


def test_infrastructure_failure_is_censored_instead_of_reward_zero() -> None:
    rows = [*attempts([True, False, False]), Outcome("task", "infra", "policy", None, True)]
    assert outcome_advantages(rows, "policy") == {}
    result = outcome_advantages(rows, "policy", minimum_group=3)
    assert result == {"0": 1.0, "1": -0.5, "2": -0.5}


@pytest.mark.parametrize("bad", ["duplicate", "policy", "ungraded"])
def test_invalid_lineage_is_refused(bad: str) -> None:
    rows = attempts([True, False, False, False])
    if bad == "duplicate":
        rows.append(rows[0])
    elif bad == "policy":
        rows.append(Outcome("other", "other", "stale", False))
    else:
        rows.append(Outcome("other", "other", "policy", None))
    with pytest.raises(ValueError, match=r"Duplicate|Off-policy|Unevaluated"):
        outcome_advantages(rows, "policy")


@pytest.mark.parametrize("train", [{"val": "a/repo"}, {"train": "B/other"}])
def test_validation_ids_and_owners_are_protected(train: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="overlap"):
        assert_training_isolation(train, {"val": "b/repo"}, set())


def test_other_protected_owners_remain_excluded() -> None:
    with pytest.raises(ValueError, match="owner"):
        assert_training_isolation({"train": "protected/repo"}, {"val": "b/repo"}, {"Protected"})
    assert_training_isolation({"train": "a/repo"}, {"val": "b/repo"}, {"Protected"})
