import json
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS, METHODS
from gemma4_agent.harnesses.kaggle_recovery import PARENT_NUMBERS, build_recovery
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def completed_parents(tmp_path: Path) -> Path:
    for method in METHODS:
        run = tmp_path / "experiments" / f"2026-10-08_{PARENT_NUMBERS[method]:03d}_{method}"
        solver = run / "config/submission"
        (solver / "prompts").mkdir(parents=True)
        (solver / "configs").mkdir()
        (solver / "prompts/system.md").write_text("Immutable original instruction\n")
        (solver / "agent.yaml").write_text("Original agent\n")
        sampling = {
            "temperature": 0.2,
            "top_p": 0.95,
            "max_output_tokens": 8192,
            "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
        }
        (solver / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling))
        (solver / "eval_config.yaml").write_text(
            yaml.safe_dump({"evaluation": EVALUATION_BUDGETS["andrey"]})
        )
        (run / "config/candidate_source.json").write_text(
            json.dumps(
                {
                    "method": method,
                    "sampling": sampling,
                    "budget_profile": "andrey",
                    "evaluation_budgets": EVALUATION_BUDGETS["andrey"],
                    "reproduction_scope": "Parent scope",
                }
            )
        )
        (run / "run.json").write_text(json.dumps({"candidate_sha256": tree_digest(solver)}))
        (run / "metrics.json").write_text(json.dumps({"status": "done"}))
        (run / "artifacts").mkdir()
        (run / "artifacts/failure_analysis.json").write_text("{}")
    return tmp_path


@pytest.mark.parametrize("method", METHODS)
def test_recovery_retains_parent_and_budgets_with_exact_baseline_control(
    completed_parents: Path, method: str
) -> None:
    parent = next((completed_parents / "experiments").glob(f"*_{PARENT_NUMBERS[method]:03d}_*"))
    old = tree_hashes(parent / "config/submission")
    solver = build_recovery(completed_parents, method, completed_parents / "candidates" / method)
    assert tree_hashes(parent / "config/submission") == old
    assert (solver / "eval_config.yaml").read_bytes() == (
        parent / "config/submission/eval_config.yaml"
    ).read_bytes()
    metadata = json.loads((solver.parent / "candidate_source.json").read_text())
    assert metadata["parent_exp"] == parent.name
    assert metadata["candidate_sha256"] == tree_digest(solver)
    if method == "baseline":
        assert tree_hashes(solver) == old
    else:
        assert metadata["sampling"]["thinking_config"]["thinking_budget"] == 1024
        assert "grep_search" not in (solver / "prompts/system.md").read_text()
        assert "{problem_description}" in (solver / "prompts/system.md").read_text()
        compile((solver / "skills/repair-helper/scripts/tools.py").read_text(), "skill.py", "exec")
        if method == "agentless":
            assert "tools: []" in (solver / "sub_agents/localize.yaml").read_text()
            assert len(yaml.safe_load((solver / "agent.yaml").read_text())["sub_agents"]) == 2
            assert (
                metadata["stage_sampling"]["query_plan"]["thinking_config"]["thinking_budget"]
                == 128
            )


def test_changed_parent_is_rejected(completed_parents: Path) -> None:
    parent = next((completed_parents / "experiments").glob("*_040_*"))
    (parent / "config/submission/prompts/system.md").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        build_recovery(completed_parents, "mini-swe-agent", completed_parents / "candidate")
