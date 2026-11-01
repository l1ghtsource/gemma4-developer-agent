import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.training.rl_artifacts import write_batch_once
from gemma4_agent.training.rl_batch import build_batch
from gemma4_agent.training.rl_rollout import Episode


def checkpoint_digest(checkpoint: Path) -> str:
    return hashlib.sha256((checkpoint / "adapter_model.safetensors").read_bytes()).hexdigest()


def run_online(
    checkpoint: Path,
    task_batches: list[list[str]],
    output: Path,
    collect: Callable[[Path, list[str], Path], list[Episode]],
    update: Callable[[Path, dict[str, Any], Path], Path],
    reload_policy: Callable[[Path], str],
    group_size: int = 4,
    max_tasks_per_update: int = 16,
    evaluate: Callable[[Path, Path], None] | None = None,
    evaluation_every: int = 8,
) -> Path:
    """Fresh small batch -> one policy update -> verified reload, every iteration.

    Callbacks belong to a registered NativeSandbox/runtime binding. This controller
    never calls task programs or consumes old exported/SFT examples on its own.
    Completed iterations are immutable; restarting requires a new registration.
    """
    if not task_batches or max_tasks_per_update < 1 or evaluation_every < 1:
        raise ValueError("Declare a finite online schedule")
    if any(not x or len(x) > max_tasks_per_update or len(set(x)) != len(x) for x in task_batches):
        raise ValueError("Each update requires a small explicit task batch")
    output.mkdir(parents=True, exist_ok=False)
    current = checkpoint
    updates = 0
    if evaluate is not None:
        if reload_policy(current) != checkpoint_digest(current):
            raise ValueError("Baseline serving checkpoint differs")
        evaluate(current, output / "baseline")
    for iteration, tasks in enumerate(task_batches):
        directory = output / f"iteration-{iteration:04d}"
        directory.mkdir()
        policy = checkpoint_digest(current)
        if reload_policy(current) != policy:
            raise ValueError("Serving reload did not verify the current checkpoint")
        request = {"iteration": iteration, "policy_sha256": policy, "tasks": tasks}
        (directory / "entered.json").write_text(json.dumps(request, indent=2))
        try:
            episodes = collect(current, tasks, directory / "rollouts")
            if {e.task_id for e in episodes} != set(tasks):
                raise ValueError("Collector changed the registered task batch")
            if checkpoint_digest(current) != policy:
                raise ValueError("Behavior checkpoint changed during collection")
            batch = build_batch(episodes, policy, group_size)
            write_batch_once(directory / "batch.json", batch)
            if not batch["rows"]:
                (directory / "completed.json").write_text(
                    json.dumps(
                        {
                            **request,
                            "status": "no_mixed_groups_no_update",
                            "checkpoint": str(current),
                        },
                        indent=2,
                    )
                )
                continue
            updated = update(current, batch, directory / "update")
            next_policy = checkpoint_digest(updated)
            if next_policy == policy:
                raise ValueError("Optimizer did not change policy weights")
            if reload_policy(updated) != next_policy:
                raise ValueError("New checkpoint failed serving reload verification")
            (directory / "completed.json").write_text(
                json.dumps(
                    {
                        **request,
                        "updated_policy_sha256": next_policy,
                        "checkpoint": str(updated),
                        "episode_count": batch["episode_count"],
                    },
                    indent=2,
                )
            )
            current = updated
            updates += 1
            if evaluate is not None and updates % evaluation_every == 0:
                evaluate(current, directory / "validation")
        except Exception as error:
            (directory / "failure.json").write_text(
                json.dumps(
                    {
                        **request,
                        "error": f"{type(error).__name__}: {error}",
                        "automatic_retry": False,
                    },
                    indent=2,
                )
            )
            raise
    if evaluate is not None and updates % evaluation_every:
        evaluate(current, output / "final-validation")
    return current
