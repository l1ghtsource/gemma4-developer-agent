import re

from gemma4_agent.training.train import (
    TARGET_MODULES,
    TrainConfig,
    chunk_bounds,
    epoch_orders,
    lora_settings,
    optimizer_steps,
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


def test_loss_chunks_cover_every_trained_position_once() -> None:
    assert chunk_bounds(2500, 1024) == [(0, 1024), (1024, 2048), (2048, 2500)]
    assert chunk_bounds(1024, 1024) == [(0, 1024)]
    assert chunk_bounds(0, 1024) == []
