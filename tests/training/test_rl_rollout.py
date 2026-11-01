import copy
from typing import Any

import pytest

from gemma4_agent.training.rl_batch import build_batch
from gemma4_agent.training.rl_rollout import (
    Episode,
    capture_request,
    decode_capture,
    exact_examples,
)
from gemma4_agent.training.rl_trainer import validate_batch

POLICY = "a" * 64


@pytest.fixture
def capture() -> tuple[dict[str, Any], dict[str, Any]]:
    request = capture_request(
        {"model": "policy", "messages": [{"role": "user", "content": "/raw/path {x}"}]}
    )
    response = {
        "id": "response-1",
        "prompt_token_ids": [2, 100, 7],
        "usage": {"prompt_tokens": 3, "completion_tokens": 3},
        "choices": [
            {
                "token_ids": [11, 50, 106],
                "finish_reason": "tool_calls",
                "logprobs": {
                    "content": [
                        {"token": f"token_id:{t}", "logprob": p}
                        for t, p in ((11, -1.1), (50, -0.5), (106, -0.01))
                    ],
                },
            }
        ],
    }
    return request, response


def test_capture_preserves_input_messages_and_exact_suffix(capture):
    request, response = capture
    before = copy.deepcopy((request, response))
    turn = decode_capture(request, response, POLICY, "processed_logprobs")
    episode = Episode("t", "k1", POLICY, True, False, (turn,))
    row = exact_examples(episode, 1.0, 8)[0]
    assert row["input_ids"] == [2, 100, 7, 11, 50, 106]
    assert row["labels"] == [-100, -100, -100, 11, 50, 106]
    assert row["behavior_logprobs"] == [-1.1, -0.5, -0.01]
    assert (request, response) == before


@pytest.mark.parametrize(
    "mutation", ["no_ids", "missing_logprob", "wrong_id", "usage", "nan", "positive", "multiple"]
)
def test_capture_rejects_missing_or_misaligned_physical_tokens(capture, mutation):
    request, response = capture
    choice = response["choices"][0]
    if mutation == "no_ids":
        choice.pop("token_ids")
    elif mutation == "missing_logprob":
        choice["logprobs"]["content"].pop()
    elif mutation == "wrong_id":
        choice["logprobs"]["content"][0]["token"] = "token_id:12"
    elif mutation == "usage":
        response["usage"]["prompt_tokens"] += 1
    elif mutation in ("nan", "positive"):
        choice["logprobs"]["content"][0]["logprob"] = float("nan") if mutation == "nan" else 1
    else:
        response["choices"].append(copy.deepcopy(choice))
    with pytest.raises(ValueError, match=r"Missing|Incomplete|Invalid|identity|usage|choices"):
        decode_capture(request, response, POLICY, "processed_logprobs")


@pytest.mark.parametrize(
    "override", [{"top_p": 0.95}, {"top_k": 10}, {"stream": True}, {"temperature": 0}, {"n": 2}]
)
def test_sampling_profile_is_explicit(override):
    with pytest.raises(ValueError, match=r"RL|profile"):
        capture_request(override)


def test_raw_logprobs_cannot_masquerade_as_sampling_probs(capture):
    with pytest.raises(ValueError, match="processed"):
        decode_capture(capture[0], capture[1], POLICY, "raw_logprobs")


def test_mixed_group_uses_all_episodes_without_negative_rebalancing(capture):
    request, response = capture
    one = decode_capture(request, response, POLICY, "processed_logprobs")
    response["id"] = "response-2"
    two = decode_capture(request, response, POLICY, "processed_logprobs")
    episodes = [
        Episode("t", "k1", POLICY, True, False, (one,)),
        Episode("t", "k2", POLICY, False, False, (two,)),
    ]
    batch = build_batch(episodes, POLICY, 2)
    assert batch["episode_count"] == 2
    assert [r["advantage"] for r in batch["rows"]] == [1.0, -1.0]
    with pytest.raises(ValueError, match="truncation"):
        exact_examples(episodes[0], 1, 5)
    with pytest.raises(ValueError, match="exactly once"):
        build_batch(episodes[:1], POLICY, 2)


def test_infrastructure_does_not_create_a_negative_label(capture):
    turn = decode_capture(capture[0], capture[1], POLICY, "processed_logprobs")
    episodes = [
        Episode("t", "1", POLICY, True, False, (turn,)),
        Episode("t", "2", POLICY, None, True, ()),
    ]
    batch = build_batch(episodes, POLICY, 2)
    assert batch["rows"] == []
    assert batch["infrastructure_censored_tasks"] == ["t"]


def test_zero_variance_is_no_update_not_bad_task(capture):
    turn = decode_capture(capture[0], capture[1], POLICY, "processed_logprobs")
    episodes = [Episode("t", str(i), POLICY, False, False, (turn,)) for i in range(2)]
    batch = build_batch(episodes, POLICY, 2)
    assert batch["rows"] == []
    assert batch["zero_variance_tasks"] == ["t"]


def test_zero_advantage_episodes_remain_in_fixed_batch_denominator(capture):
    request, response = capture
    episodes = []
    for task, results in (("mixed", (True, False)), ("solved", (True, True))):
        for i, resolved in enumerate(results):
            response["id"] = f"{task}-{i}"
            turn = decode_capture(request, response, POLICY, "processed_logprobs")
            episodes.append(Episode(task, f"{task}-{i}", POLICY, resolved, False, (turn,)))
    batch = build_batch(episodes, POLICY, 2)
    assert batch["episode_count"] == 4
    assert batch["active_episode_count"] == 2
    assert len(batch["rows"]) == 2


def test_trainer_rejects_observation_loss_before_model_load(tmp_path, capture):
    from gemma4_agent.training.rl_online import checkpoint_digest

    (tmp_path / "adapter_model.safetensors").write_bytes(b"model")
    policy = checkpoint_digest(tmp_path)
    request, response = capture
    t1 = decode_capture(request, response, policy, "processed_logprobs")
    response["id"] = "other"
    t2 = decode_capture(request, response, policy, "processed_logprobs")
    batch = build_batch(
        [
            Episode("t", "1", policy, True, False, (t1,)),
            Episode("t", "2", policy, False, False, (t2,)),
        ],
        policy,
        2,
    )
    validate_batch(batch, tmp_path)
    batch["rows"][0]["labels"][0] = 2
    with pytest.raises(ValueError, match="Observation"):
        validate_batch(batch, tmp_path)


def test_capture_explicitly_overrides_checkpoint_generation_config():
    request = capture_request({"model": "policy", "messages": []})
    defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    effective = defaults | request
    assert effective["top_k"] == -1
    assert effective["top_p"] == 1.0
    assert effective["temperature"] == 0.7
    assert effective["min_p"] == 0
    assert effective["presence_penalty"] == effective["frequency_penalty"] == 0
    assert effective["repetition_penalty"] == 1
