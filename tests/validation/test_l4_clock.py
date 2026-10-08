import pytest

from gemma4_agent.evaluation.l4_clock import L4Clock


def test_virtual_clock_replaces_model_time_and_resets_uncached_prompt_after_compaction() -> None:
    clock = L4Clock()
    first = clock.record(1000, 100, 2.0)
    second = clock.record(1200, 50, 1.0)
    third = clock.record(600, 20, 0.5)
    assert [c["new_prompt_tokens"] for c in clock.calls] == [1000, 200, 600]
    assert first == pytest.approx(3.635)
    assert clock.elapsed(10.0) == pytest.approx(6.5 + first + second + third)


def test_output_thinking_is_charged_once_in_total_completion_tokens() -> None:
    clock = L4Clock()
    assert clock.record(0, 8192, 0) == pytest.approx(236.7488)


@pytest.mark.parametrize(("prompt", "output", "wall"), [(-1, 1, 1), (1, -1, 1), (1, 1, -1)])
def test_negative_measurements_are_rejected(prompt: int, output: int, wall: float) -> None:
    with pytest.raises(ValueError, match="Negative"):
        L4Clock().record(prompt, output, wall)
