import hashlib
import json

import pytest

from gemma4_agent.training.rl_native import NativeRL
from gemma4_agent.training.rl_prepare import prepare_native_runtime


@pytest.fixture
def source(tmp_path, monkeypatch):
    from gemma4_agent.training import rl_prepare

    monkeypatch.setattr(rl_prepare, "check_working_storage", lambda *args: {})
    root = tmp_path / "source"
    (root / "splits").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "scripts/test.py").write_text("value = 1\n")
    train = root / "splits/train.jsonl"
    train.write_text("".join(json.dumps({"instance_id": f"t{i}"}) + "\n" for i in range(1752)))
    val = root / "splits/val.jsonl"
    val.write_text(json.dumps({"instance_id": "validation"}) + "\n")
    plan = tmp_path / "plan.json"
    group = {
        "name": "group",
        "tasks": "splits/train.jsonl",
        "sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
    }
    plan.write_text(
        json.dumps(
            {
                "stages": {"andrey1752": [group]},
                "validation": {
                    "tasks": "splits/val.jsonl",
                    "sha256": hashlib.sha256(val.read_bytes()).hexdigest(),
                },
            }
        )
    )
    return root, plan


def test_preparation_copies_runtime_source_and_preserves_task_bytes_without_execution(
    tmp_path, source
):
    root, plan = source
    config = prepare_native_runtime(
        root,
        plan,
        tmp_path / "checkpoint",
        tmp_path / "base",
        tmp_path / "new",
        tmp_path,
        tmp_path,
        iterations=2,
        tasks_per_update=2,
    )
    assert config["task_batches"] == [["t0", "t1"], ["t2", "t3"]]
    assert config["model_or_task_calls_at_preparation"] == 0
    assert config["objective"]["normalization_tokens"] == 32768
    target = tmp_path / "new/native/scripts/test.py"
    assert target.read_bytes() == (root / "scripts/test.py").read_bytes()
    target.write_text("value = 2\n")
    assert (root / "scripts/test.py").read_text() == "value = 1\n"
    with pytest.raises(ValueError, match="Native source changed"):
        NativeRL(config)


def test_changed_dataset_fails_before_new_runtime_is_created(tmp_path, source):
    root, plan = source
    (root / "splits/train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="task bytes"):
        prepare_native_runtime(
            root,
            plan,
            tmp_path / "checkpoint",
            tmp_path / "base",
            tmp_path / "new",
            tmp_path,
            tmp_path,
            iterations=1,
        )
    assert not (tmp_path / "new").exists()
