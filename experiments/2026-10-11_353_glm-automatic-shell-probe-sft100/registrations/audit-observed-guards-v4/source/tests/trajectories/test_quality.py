from copy import deepcopy
from typing import Any

import pytest

from gemma4_agent.trajectories.quality import encoding_errors, observation_mask_errors


@pytest.fixture
def record() -> dict[str, Any]:
    return {
        "encoding": {
            "input_ids": [1, 2, 3, 4],
            "loss_mask": [0, 1, 0, 1],
            "labels": [-100, 2, -100, 4],
            "assistant_target_tokens": 2,
        }
    }


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ({"labels": [1, 2, 3, 4]}, "labels_do_not_match_mask"),
        ({"loss_mask": [0, 1, 0]}, "encoding_length_mismatch"),
        ({"assistant_target_tokens": 3}, "target_count_mismatch"),
    ],
)
def test_detects_silent_collator_corruption(
    record: dict[str, Any], mutation: dict[str, Any], expected: str
) -> None:
    record["encoding"].update(mutation)
    assert expected in encoding_errors(record)


def test_valid_pretokenized_labels_are_retained(record: dict[str, Any]) -> None:
    original = deepcopy(record)
    assert encoding_errors(record) == []
    assert record == original


def test_observation_mask_detects_overlap_at_token_boundary() -> None:
    class Tokenizer:
        def apply_chat_template(self, *_: Any, **__: Any) -> str:
            return "action{observation}next"

        def __call__(self, *_: Any, **__: Any) -> dict[str, Any]:
            return {"input_ids": [1, 2, 3], "offset_mapping": [(0, 7), (7, 19), (19, 23)]}

    value = {
        "messages": [{"role": "tool", "content": "{observation}", "tool_call_id": "x"}],
        "tools": [],
        "encoding": {"input_ids": [1, 2, 3], "loss_mask": [1, 0, 0]},
    }
    assert observation_mask_errors(value, Tokenizer()) == ["observation_has_training_loss:x"]
    value["encoding"]["loss_mask"] = [0, 0, 1]
    assert observation_mask_errors(value, Tokenizer()) == []
