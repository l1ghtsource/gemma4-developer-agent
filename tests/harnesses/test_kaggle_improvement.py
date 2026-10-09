import json
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS, METHODS
from gemma4_agent.harnesses.kaggle_improvement import PARENTS, build_improvement
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def parents(tmp_path: Path) -> Path:
    for method in METHODS:
        run = tmp_path / "experiments" / f"2026-10-08_{PARENTS[method]:03d}_{method}"
        submission = run / "config/submission"
        (submission / "prompts").mkdir(parents=True)
        (submission / "configs").mkdir()
        (submission / "agent.yaml").write_text(
            "name: original_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\n"
            "instruction: !include prompts/system.md\n"
            "tools:\n  - read_file\n  - submit_patch\n  - get_status\n"
            "generate_content_config: !include configs/sampling.yaml\n"
        )
        (submission / "prompts/system.md").write_text(
            "270 virtual L4 seconds, 45 counted tools and 80 model turns\n"
            "Issue:\n{problem_description}\n\nHints:\n{hints?}\n"
        )
        sampling = {
            "temperature": 0.2,
            "top_p": 0.95,
            "max_output_tokens": 4096,
            "thinking_config": {"include_thoughts": True, "thinking_budget": 1024},
        }
        (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling))
        (run / "config/candidate_source.json").write_text(json.dumps({"method": method}))
        (run / "run.json").write_text(
            json.dumps(
                {
                    "candidate_sha256": tree_digest(submission),
                    "effective_config": {"sampling": sampling},
                }
            )
        )
        (run / "metrics.json").write_text(json.dumps({"status": "done"}))
    return tmp_path


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "variant",
    [
        "control240",
        "efficient",
        "guarded",
        "guarded-tools-v2",
        "efficient-finish",
        "guarded-finish",
        "retained",
        "retained-finish",
    ],
)
def test_parent_is_preserved_and_each_exact_package_declares_the_common_budget(
    parents: Path, method: str, variant: str
) -> None:
    parent = next((parents / "experiments").glob(f"*_{PARENTS[method]:03d}_*"))
    hashes = tree_hashes(parent / "config/submission")
    submission = build_improvement(parents, method, variant, parents / "candidate")
    assert tree_hashes(parent / "config/submission") == hashes
    assert (
        yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
        == EVALUATION_BUDGETS["conservative"]
    )
    metadata = json.loads((submission.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(submission)
    if variant != "control240":
        assert "{hints?}" not in (submission / "prompts/system.md").read_text()
        assert metadata["sampling"]["max_output_tokens"] == (
            4096 if variant.startswith("retained") else 2048
        )
    if variant.startswith("guarded"):
        yaml_text = (
            submission / ("sub_agents/repair.yaml" if variant.endswith("-finish") else "agent.yaml")
        ).read_text()
        assert "write_file" not in yaml_text
        assert "edit_file" not in yaml_text
        assert "run_command" not in yaml_text
        compile((submission / "skills/workbench/scripts/tools.py").read_text(), "tools.py", "exec")
    if variant.endswith("-finish"):
        repair = (submission / "sub_agents/repair.yaml").read_text()
        finish = (submission / "sub_agents/finish.yaml").read_text()
        assert "submit_patch" not in repair
        assert "submit_patch" in finish
        assert "include_contents: none" in finish
        assert metadata["stage_sampling"]["finish"]["thinking_config"]["thinking_budget"] == 0
