import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from gemma4_agent.training.on_policy import Outcome, outcome_advantages
from gemma4_agent.training.rl_rollout import Episode, RolloutTurn, decode_capture, exact_examples


def load_capture_index(paths: list[Path], policy: str) -> dict[str, RolloutTurn]:
    index = {}
    for path in paths:
        if path.suffix == ".gz":
            with gzip.open(path, "rt") as stream:
                record = json.load(stream)
        else:
            record = json.loads(path.read_text())
        if record.get("capture_error") or record.get("policy_sha256") != policy:
            raise ValueError(f"Invalid or off-policy capture: {path}")
        turn = decode_capture(record["request"], record["response"], policy, "processed_logprobs")
        if turn.response_id in index:
            raise ValueError("Duplicate physical response identity")
        index[turn.response_id] = turn
    return index


def build_batch(
    episodes: list[Episode], policy: str, group_size: int = 4, max_context: int = 32768
) -> dict[str, Any]:
    if group_size < 2:
        raise ValueError("RLOO requires at least two attempts")
    outcomes = [
        Outcome(e.task_id, e.attempt_id, e.policy_sha256, e.resolved, e.infrastructure_error)
        for e in episodes
    ]
    # Existing isolation/identity checks apply before any exclusion or weighting.
    advantage = outcome_advantages(outcomes, policy, minimum_group=group_size)
    tasks: dict[str, list[Episode]] = defaultdict(list)
    for episode in episodes:
        tasks[episode.task_id].append(episode)
    if not tasks or any(len(group) != group_size for group in tasks.values()):
        raise ValueError("Batch must contain every planned attempt exactly once")
    rows = []
    response_ids = set()
    active_episodes = 0
    evaluated = []
    zero_variance, censored = [], []
    for task, group in tasks.items():
        if any(e.infrastructure_error for e in group):
            censored.append(task)
            continue
        if any(type(e.resolved) is not bool or not e.turns for e in group):
            raise ValueError("Missing native grade or exact actor generations")
        evaluated.extend({"task_id": e.task_id, "attempt_id": e.attempt_id} for e in group)
        if not any(e.attempt_id in advantage for e in group):
            zero_variance.append(task)
            continue
        for episode in group:
            active_episodes += 1
            for row in exact_examples(episode, advantage[episode.attempt_id], max_context):
                if row["id"] in response_ids:
                    raise ValueError("A physical generation was assigned to multiple episodes")
                response_ids.add(row["id"])
                rows.append(row)
    return {
        "schema": "exact_rl_batch_v1",
        "policy_sha256": policy,
        "episode_count": len(evaluated),
        "active_episode_count": active_episodes,
        "evaluated_attempts": evaluated,
        "group_size": group_size,
        "tasks": sorted(tasks),
        "zero_variance_tasks": zero_variance,
        "infrastructure_censored_tasks": censored,
        "rows": rows,
    }
