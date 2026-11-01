import hashlib
import json

import pytest

from gemma4_agent.training.rl_artifacts import retire_previous_optimizer, write_batch_once


def successor(root, index):
    directory = root / f"iteration-{index}" / "update"
    (directory / "adapter").mkdir(parents=True)
    adapter = directory / "adapter/adapter_model.safetensors"
    adapter.write_bytes(f"adapter-{index}".encode())
    (directory / "optimizer.pt").write_bytes(f"adam-{index}".encode())
    (directory / "completed.json").write_text(
        json.dumps(
            {
                "updated_policy_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
                "cumulative_optimizer_steps": index + 1,
            }
        )
    )
    return directory


def test_batch_is_stored_once_and_a_mismatch_cannot_replace_tokens(tmp_path):
    path = tmp_path / "batch.json"
    batch = {"input_ids": [2, 55, 107], "labels": [-100, -100, 107]}
    write_batch_once(path, batch)
    before = path.stat()
    write_batch_once(path, batch)
    assert path.stat().st_ino == before.st_ino
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(ValueError, match="differs"):
        write_batch_once(path, {"input_ids": [2, 99, 107]})
    assert json.loads(path.read_text()) == batch


def test_latest_adam_retention_keeps_all_exports_and_exact_retirement_hashes(tmp_path):
    previous = None
    for i in range(4):
        directory = successor(tmp_path, i)
        retire_previous_optimizer(previous, directory, tmp_path)
        if previous:
            assert not previous.exists()
            receipt = json.loads((directory / "optimizer-retirement-completed.json").read_text())
            assert receipt["retired_sha256"] == hashlib.sha256(f"adam-{i - 1}".encode()).hexdigest()
            assert receipt["successor_step"] == i + 1
        previous = directory / "optimizer.pt"
    assert len(list(tmp_path.glob("*/update/optimizer.pt"))) == 1
    assert len(list(tmp_path.glob("*/update/adapter/adapter_model.safetensors"))) == 4
    assert len(list(tmp_path.glob("*/update/completed.json"))) == 4


@pytest.mark.parametrize(
    "failure", ["missing_state", "empty_state", "missing_completed", "bad_export"]
)
def test_incomplete_successor_cannot_remove_old_adam(tmp_path, failure):
    old = successor(tmp_path, 0) / "optimizer.pt"
    current = successor(tmp_path, 1)
    if failure == "missing_state":
        (current / "optimizer.pt").unlink()
    elif failure == "empty_state":
        (current / "optimizer.pt").write_bytes(b"")
    elif failure == "missing_completed":
        (current / "completed.json").unlink()
    else:
        (current / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises((ValueError, FileNotFoundError)):
        retire_previous_optimizer(old, current, tmp_path)
    assert old.read_bytes() == b"adam-0"


def test_external_initialization_state_is_preserved(tmp_path):
    external = successor(tmp_path / "external", 0) / "optimizer.pt"
    current = successor(tmp_path / "owned", 1)
    retire_previous_optimizer(external, current, tmp_path / "owned")
    assert external.read_bytes() == b"adam-0"
    with pytest.raises(ValueError, match="current"):
        retire_previous_optimizer(current / "optimizer.pt", current, tmp_path / "owned")
