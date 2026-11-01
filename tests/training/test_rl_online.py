import json
from dataclasses import replace

import pytest

from gemma4_agent.training.rl_online import checkpoint_digest, run_online
from gemma4_agent.training.rl_rollout import Episode, RolloutTurn


def make_turn(policy, identity):
    return RolloutTurn(
        identity, policy, (2, 9), (10, 106), (-0.7, -0.2), 0.7, "stop", "a" * 64, "b" * 64
    )


def test_every_small_batch_collects_from_new_policy_and_evaluates_same_checkpoint(tmp_path):
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "adapter_model.safetensors").write_bytes(b"rft")
    collected, updates, evaluations = [], [], []

    def collect(checkpoint, tasks, output):
        policy = checkpoint_digest(checkpoint)
        collected.append(policy)
        return [
            Episode(t, f"{t}-{i}", policy, i == 0, False, (make_turn(policy, f"{t}-{i}"),))
            for t in tasks
            for i in range(2)
        ]

    def update(checkpoint, batch, output):
        assert batch["policy_sha256"] == checkpoint_digest(checkpoint)
        assert batch["episode_count"] == 2
        updates.append(batch)
        output.mkdir()
        (output / "adapter_model.safetensors").write_bytes(f"rl-{len(updates)}".encode())
        return output

    def evaluate(checkpoint, output):
        evaluations.append(checkpoint_digest(checkpoint))

    result = run_online(
        initial,
        [["t1"], ["t2"]],
        tmp_path / "run",
        collect,
        update,
        checkpoint_digest,
        group_size=2,
        evaluate=evaluate,
    )
    assert len(updates) == 2
    assert collected[0] != collected[1]
    assert collected[1] == checkpoint_digest(tmp_path / "run/iteration-0000/update")
    assert evaluations == [collected[0], checkpoint_digest(result)]
    assert (tmp_path / "run/iteration-0001/completed.json").exists()


def test_off_policy_generation_stops_before_optimizer_and_preserves_failure(tmp_path):
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "adapter_model.safetensors").write_bytes(b"rft")
    calls = []

    def collect(checkpoint, tasks, output):
        policy = checkpoint_digest(checkpoint)
        old = replace(make_turn(policy, "old"), policy_sha256="f" * 64)
        return [
            Episode("t", "1", policy, True, False, (old,)),
            Episode("t", "2", policy, False, False, (make_turn(policy, "new"),)),
        ]

    def update(checkpoint, batch, output):
        calls.append(True)
        return checkpoint

    with pytest.raises(ValueError, match="Mixed policy"):
        run_online(
            initial, [["t"]], tmp_path / "run", collect, update, checkpoint_digest, group_size=2
        )
    assert not calls
    failure = json.loads((tmp_path / "run/iteration-0000/failure.json").read_text())
    assert failure["automatic_retry"] is False


def test_zero_variance_moves_to_next_fresh_tasks_without_training(tmp_path):
    initial = tmp_path / "initial"
    initial.mkdir()
    (initial / "adapter_model.safetensors").write_bytes(b"rft")
    tasks_seen = []

    def collect(checkpoint, tasks, output):
        policy = checkpoint_digest(checkpoint)
        tasks_seen.extend(tasks)
        return [
            Episode(tasks[0], str(i), policy, False, False, (make_turn(policy, f"{tasks[0]}-{i}"),))
            for i in range(2)
        ]

    def update(checkpoint, batch, output):
        pytest.fail("Zero-variance tasks must not cause an optimizer update")

    result = run_online(
        initial,
        [["t1"], ["t2"]],
        tmp_path / "run",
        collect,
        update,
        checkpoint_digest,
        group_size=2,
    )
    assert result == initial
    assert tasks_seen == ["t1", "t2"]


def test_large_collection_before_update_is_rejected(tmp_path):
    def unused(*args):
        pytest.fail("Invalid schedule must fail before work")

    with pytest.raises(ValueError, match="small explicit"):
        run_online(
            tmp_path, [[str(i) for i in range(17)]], tmp_path / "run", unused, unused, unused
        )
