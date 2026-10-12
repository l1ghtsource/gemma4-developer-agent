from types import SimpleNamespace

import pytest

from gemma4_agent.training.weights import gpu_placement, memory_fractions, parity, training_memory


def test_training_memory_keeps_a_reserve_on_every_gpu() -> None:
    assert training_memory({6: 64000, 7: 81000}) == {0: "57856MiB", 1: "74856MiB"}


def test_a_gpu_without_room_stops_training() -> None:
    with pytest.raises(RuntimeError, match="GPU 6: 20000 MiB free"):
        training_memory({6: 20000, 7: 81000})


def test_parity_tolerates_one_near_tie_in_a_hundred() -> None:
    reference = [(t, -0.1) for t in range(100)]
    served = [(t, -0.12) for t in range(99)] + [(999, -0.7)]
    result = parity(reference, served)
    assert (result.positions, result.agreement, result.passed) == (100, 0.99, True)
    assert result.mean_abs_diff == pytest.approx(0.02)


def test_parity_fails_on_disagreement_or_drift() -> None:
    reference = [(t, -0.1) for t in range(10)]
    assert not parity(reference, [(t + 1, -0.1) for t in range(10)]).passed
    assert not parity(reference, [(t, -0.3) for t in range(10)]).passed


def test_memory_fractions_leave_the_reserve_free_on_every_gpu() -> None:
    assert memory_fractions({6: (64000, 81559), 7: (81000, 81559)}) == {0: 0.709, 1: 0.917}


def test_gpu_placement_lists_the_distinct_devices() -> None:
    model = SimpleNamespace(hf_device_map={"a": 0, "b": 1, "c": 1})
    assert gpu_placement(model) == ["0", "1"]


def test_gpu_placement_rejects_offloaded_layers() -> None:
    model = SimpleNamespace(hf_device_map={"a": 0, "b": "cpu", "c": 1})
    with pytest.raises(RuntimeError, match="cpu"):
        gpu_placement(model)
