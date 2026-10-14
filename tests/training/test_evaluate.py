import json
from pathlib import Path

import pytest

from gemma4_agent.training.evaluate import candidate, fixed_benchmark_ids, run_benchmark


def test_subset_is_label_free_deterministic_and_source_ordered() -> None:
    ids = [str(i) for i in range(317)]
    subset = fixed_benchmark_ids(ids, 60, "gemma-action-sft60-v1")
    assert len(subset) == len(set(subset)) == 60
    assert subset == fixed_benchmark_ids(ids, 60, "gemma-action-sft60-v1")
    assert subset == [iid for iid in ids if iid in set(subset)]
    assert subset != ids[:60]


@pytest.mark.parametrize(("ids", "count"), [(["a", "a"], 1), (["a"], 2), (["a"], 0)])
def test_invalid_cohort_cannot_be_reselected(ids: list[str], count: int) -> None:
    with pytest.raises(ValueError, match="Invalid fixed"):
        fixed_benchmark_ids(ids, count, "seed")


def test_adapter_is_only_solver_change(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    submission = parent / "config/submission"
    submission.mkdir(parents=True)
    original = "name: agent\nmodel: gemma\ninstruction: !include prompts/system.md\n"
    (submission / "agent.yaml").write_text(original)
    (parent / "config/candidate_source.json").write_text(json.dumps({"method": "baseline"}))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("adapter config")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    output = tmp_path / "prepared"
    candidate(tmp_path, parent, output, "trained", adapter)
    assert (output / "submission/agent.yaml").read_text().replace(
        "adapter: action_sft_v1\n", ""
    ) == original
    assert (
        output / "submission/adapters/action_sft_v1/adapter_model.safetensors"
    ).read_bytes() == b"weights"
    assert (submission / "agent.yaml").read_text() == original


def test_controller_failure_records_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"directory": str(tmp_path)}))

    def fail(path: Path) -> None:
        raise FileNotFoundError("missing model manifest")

    monkeypatch.setattr("gemma4_agent.training.evaluate._run_benchmark", fail)
    with pytest.raises(FileNotFoundError, match="missing model"):
        run_benchmark(plan)
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["stage"] == "failed"
    assert state["previous_state"] is None
