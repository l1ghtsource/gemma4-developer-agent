import json
from pathlib import Path

import pytest

from gemma4_agent.training.data import prepare_training_data, validate_encoding
from gemma4_agent.training.model import target_regex
from gemma4_agent.trajectories.contracts import digest, write_json


@pytest.fixture
def record() -> dict:
    return {
        "instance_id": "train-1",
        "repo": "train/repo",
        "base_commit": "abc",
        "patch_sha256": "patch",
        "budget": {"passed": True},
        "encoding": {
            "input_ids": [2, 9, 10, 11],
            "labels": [-100, -100, 10, 11],
            "loss_mask": [0, 0, 1, 1],
        },
    }


@pytest.mark.parametrize("kind", ["length", "label", "empty", "truncate", "budget"])
def test_encoding_rejects_invalid_targets(record: dict, kind: str) -> None:
    maximum = 4
    if kind == "length":
        record["encoding"]["loss_mask"].pop()
    elif kind == "label":
        record["encoding"]["labels"][1] = 9
    elif kind == "empty":
        record["encoding"]["labels"] = [-100] * 4
        record["encoding"]["loss_mask"] = [0] * 4
    elif kind == "truncate":
        maximum = 3
    else:
        record["budget"]["passed"] = False
    with pytest.raises(ValueError, match=r"Inconsistent|Target|No shifted|truncate|budget"):
        validate_encoding(record, maximum)


@pytest.mark.parametrize("repo", ["eval/repo", "eval/other"])
def test_owner_disjointness_is_enforced(tmp_path: Path, record: dict, repo: str) -> None:
    record["repo"] = repo
    source, audit, cv = (tmp_path / name for name in ("source.jsonl", "audit.json", "cv.json"))
    source.write_text(json.dumps(record) + "\n")
    write_json(audit, {"sft_sha256": digest(source), "accepted": 1})
    write_json(
        cv,
        {
            "task_bindings": {"eval-1": {}},
            "metadata": [{"instance_id": "eval-1", "repo": "eval/repo"}],
        },
    )
    with pytest.raises(ValueError, match="owner family"):
        prepare_training_data(source, audit, cv, tmp_path / "export")


def test_partial_audit_is_declared_without_losing_masks(tmp_path: Path, record: dict) -> None:
    source, audit, cv = (tmp_path / name for name in ("source.jsonl", "audit.json", "cv.json"))
    source.write_text(json.dumps(record) + "\n")
    write_json(
        audit,
        {
            "sft_sha256": digest(source),
            "accepted": 1,
            "planned": 1000,
            "completed": 977,
            "complete": False,
        },
    )
    write_json(
        cv,
        {
            "task_bindings": {"eval-1": {}},
            "metadata": [{"instance_id": "eval-1", "repo": "eval/repo"}],
        },
    )
    result = prepare_training_data(source, audit, cv, tmp_path / "export")
    assert result["source_complete"] is False
    assert result["target_tokens"] == 2
    assert json.loads((tmp_path / "export/train.jsonl").read_text())["labels"] == [
        -100,
        -100,
        10,
        11,
    ]


def test_shared_kv_targets_are_excluded() -> None:
    import re

    regex = target_regex(["sliding_attention"] * 5 + ["full_attention"])
    assert re.fullmatch(regex, "model.language_model.layers.4.self_attn.k_proj")
    assert not re.fullmatch(regex, "model.language_model.layers.5.self_attn.k_proj")
    assert re.fullmatch(regex, "model.language_model.layers.5.self_attn.q_proj")
    assert not re.fullmatch(regex, "model.vision_tower.layers.1.mlp.down_proj")
