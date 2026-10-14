import re

import pytest

from gemma4_agent.training.train import (
    TARGET_MODULES,
    TrainConfig,
    chunk_bounds,
    epoch_orders,
    lora_settings,
    lr_factor,
    optimizer_steps,
    window_sizes,
)


def test_targets_are_language_model_projections_only() -> None:
    pattern = re.compile(TARGET_MODULES)
    assert pattern.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert pattern.fullmatch("model.language_model.layers.3.mlp.down_proj")
    assert not pattern.fullmatch("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert not pattern.fullmatch("lm_head")


def test_lora_settings_follow_the_spec() -> None:
    settings = lora_settings(TrainConfig())
    assert (settings["r"], settings["lora_alpha"], settings["lora_dropout"]) == (16, 32, 0.05)
    assert settings["target_modules"] == TARGET_MODULES


def test_epochs_reshuffle_deterministically() -> None:
    first = epoch_orders(10, 3, 7)
    assert first == epoch_orders(10, 3, 7)
    assert all(sorted(order) == list(range(10)) for order in first)
    assert first[0] != first[1]


def test_optimizer_steps_count_partial_windows() -> None:
    assert optimizer_steps(217, 3, 8) == 3 * 28


def test_windows_are_full_except_a_shorter_last_one() -> None:
    assert window_sizes(217, 8) == [8] * 27 + [1]
    assert window_sizes(16, 8) == [8, 8]
    assert window_sizes(3, 8) == [3]
    assert window_sizes(0, 8) == []


@pytest.mark.parametrize(("count", "accumulation"), [(217, 8), (16, 8), (3, 8), (9, 1), (0, 4)])
def test_the_windows_cover_every_row_and_set_the_optimizer_steps(
    count: int, accumulation: int
) -> None:
    sizes = window_sizes(count, accumulation)
    assert sum(sizes) == count
    assert max(sizes, default=0) <= accumulation
    assert optimizer_steps(count, 3, accumulation) == 3 * len(sizes)


def test_the_first_step_is_warm_not_zero_and_the_last_is_cooled_not_zero() -> None:
    assert lr_factor(0, 4, 84) == 0.25
    assert lr_factor(3, 4, 84) == 1.0
    assert lr_factor(4, 4, 84) == 1.0
    assert 0 < lr_factor(83, 4, 84) < 0.01


def test_the_rate_never_rises_after_warmup() -> None:
    factors = [lr_factor(step, 4, 84) for step in range(4, 84)]
    assert factors == sorted(factors, reverse=True)
    assert [lr_factor(step, 4, 84) for step in range(4)] == [0.25, 0.5, 0.75, 1.0]


def test_the_step_after_a_warmup_only_run_does_not_divide_by_zero() -> None:
    assert lr_factor(1, 1, 1) == 1.0


def test_loss_chunks_cover_every_trained_position_once() -> None:
    assert chunk_bounds(2500, 1024) == [(0, 1024), (1024, 2048), (2048, 2500)]
    assert chunk_bounds(1024, 1024) == [(0, 1024)]
    assert chunk_bounds(0, 1024) == []
