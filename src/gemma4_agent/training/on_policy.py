from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    task_id: str
    attempt_id: str
    policy_sha256: str
    resolved: bool | None
    infrastructure_error: bool = False


def outcome_advantages(
    outcomes: list[Outcome], policy_sha256: str, minimum_group: int = 4
) -> dict[str, float]:
    """Binary terminal-outcome RLOO; infrastructure failures have no reward label."""
    if minimum_group < 2 or not policy_sha256:
        raise ValueError("Need a policy identity and at least two attempts per group")
    seen: set[str] = set()
    groups: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        if outcome.attempt_id in seen:
            raise ValueError("Duplicate attempt")
        seen.add(outcome.attempt_id)
        if outcome.policy_sha256 != policy_sha256:
            raise ValueError("Off-policy attempt")
        if outcome.infrastructure_error:
            continue
        if type(outcome.resolved) is not bool:
            raise ValueError("Unevaluated attempt cannot receive a reward")
        groups[outcome.task_id].append(outcome)
    result = {}
    for group in groups.values():
        if len(group) < minimum_group:
            continue
        successes = sum(bool(item.resolved) for item in group)
        if successes in (0, len(group)):
            continue
        for item in group:
            reward = float(bool(item.resolved))
            result[item.attempt_id] = reward - (successes - reward) / (len(group) - 1)
    return result


def assert_training_isolation(
    train: dict[str, str], validation: dict[str, str], protected_owners: set[str]
) -> None:
    """Check task IDs and owner families, without opening validation outcomes."""
    if not train or not validation:
        raise ValueError("Empty training or validation split")
    if train.keys() & validation.keys():
        raise ValueError("Training/validation task overlap")
    train_owners = {repo.split("/")[0].casefold() for repo in train.values()}
    excluded = {repo.split("/")[0].casefold() for repo in validation.values()}
    excluded.update(owner.casefold() for owner in protected_owners)
    if train_owners & excluded:
        raise ValueError("Training/protected owner overlap")
