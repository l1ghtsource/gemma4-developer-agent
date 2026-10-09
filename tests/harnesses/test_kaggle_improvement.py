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
        "command-only",
        "command-workbench",
        "command-workbench-staged",
        "builtin-action",
        "builtin-action-fast",
        "complete-import",
        "complete-test",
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
        expected_output = (
            3072
            if variant == "builtin-action-fast"
            else 4096
            if variant.startswith(("retained", "command-", "builtin-action", "complete-"))
            else 2048
        )
        assert metadata["sampling"]["max_output_tokens"] == expected_output
    if variant.startswith("builtin-action"):
        config = (submission / "agent.yaml").read_text()
        assert "skills:" not in config
        assert "- edit_file" in config
        assert "- write_file" in config
        assert not (submission / "skills").exists()
        prompt = (submission / "prompts/system.md").read_text()
        assert "run_skill_script" not in prompt
        assert "check times out" in prompt
        assert metadata["compatibility_requirements"]["stock_workspace_only"]
    if variant.startswith("guarded"):
        yaml_text = (
            submission / ("sub_agents/repair.yaml" if variant.endswith("-finish") else "agent.yaml")
        ).read_text()
        assert "write_file" not in yaml_text
        assert "edit_file" not in yaml_text
        assert "run_command" not in yaml_text
        compile((submission / "skills/workbench/scripts/tools.py").read_text(), "tools.py", "exec")
    if variant.endswith(("-finish", "-staged")):
        repair = (submission / "sub_agents/repair.yaml").read_text()
        finish = (submission / "sub_agents/finish.yaml").read_text()
        assert "submit_patch" not in repair
        assert "submit_patch" in finish
        assert "include_contents: none" in finish
        assert metadata["stage_sampling"]["finish"]["thinking_config"]["thinking_budget"] == 0
    if variant == "command-only":
        config = (submission / "agent.yaml").read_text()
        assert "read_file" not in config
        assert "skills:" not in config
        assert "- run_command" in config
        prompt = (submission / "prompts/system.md").read_text()
        assert "old_string" not in prompt
        assert "ast.parse" in prompt
    if variant.startswith("command-workbench"):
        assert (submission / "skills/command-workbench/scripts/bootstrap.py").is_file()
        assert "OBSERVED_SHA" in (submission / "prompts/system.md").read_text()
    if variant == "command-workbench-staged":
        root = yaml.safe_load((submission / "agent.yaml").read_text())
        assert root["sub_agents"][0]["config_path"] == "sub_agents/bootstrap.yaml"
        assert root["sub_agents"][-1]["config_path"] == "sub_agents/finish.yaml"
        repair = (submission / "sub_agents/repair.yaml").read_text()
        assert "skills:" not in repair
        assert "include_contents: none" in repair
        prompt = (submission / "prompts/system.md").read_text()
        assert "{workspace_ready}" in prompt
        assert prompt.count("{problem_description}") == 1
        assert "run_skill_script" not in prompt
        assert "submit_patch" not in prompt
        assert metadata["compatibility_requirements"]["guarded_edit"]
        assert (
            metadata["stage_sampling"]["bootstrap"]["thinking_config"]["include_thoughts"] is False
        )


@pytest.mark.parametrize("variant", ["command-only", "complete-import", "complete-test"])
def test_command_tools_keep_agentless_planning_context_and_original_sampling(
    parents: Path, variant: str
) -> None:
    parent = next((parents / "experiments").glob(f"*_{PARENTS['agentless']:03d}_*"))
    original = parent / "config/submission"
    stages = original / "sub_agents"
    stages.mkdir()
    repair = (original / "agent.yaml").read_text() + (
        "skills:\n- skills/repair-helper\ninclude_contents: none\n"
    )
    (stages / "repair.yaml").write_text(repair)
    planner = "name: planner\noutput_key: query_plan\ninclude_contents: none\ntools: []\n"
    (stages / "localize.yaml").write_text(planner)
    (original / "agent.yaml").write_text(
        "agent_class: SequentialAgent\nname: original_workflow\nsub_agents:\n"
        "- config_path: sub_agents/localize.yaml\n- config_path: sub_agents/repair.yaml\n"
    )
    (original / "skills/repair-helper").mkdir(parents=True)
    prompt = original / "prompts/system.md"
    prompt.write_text(
        "Use the query plan to localize.\n\nExecution contract:\n"
        + prompt.read_text()
        + "\nIssue query plan:\n{query_plan?}\n"
    )
    plan = json.loads((parent / "run.json").read_text())
    plan["candidate_sha256"] = tree_digest(original)
    (parent / "run.json").write_text(json.dumps(plan))
    submission = build_improvement(parents, "agentless", variant, parents / "command")
    assert (submission / "agent.yaml").read_bytes() == (original / "agent.yaml").read_bytes()
    assert (submission / "sub_agents/localize.yaml").read_text() == planner
    assert (submission / "configs/sampling.yaml").read_bytes() == (
        original / "configs/sampling.yaml"
    ).read_bytes()
    assert "- run_command" in (submission / "sub_agents/repair.yaml").read_text()
    assert "skills:" not in (submission / "sub_agents/repair.yaml").read_text()
    assert not (submission / "skills").exists()
    assert "{query_plan?}" in (submission / "prompts/system.md").read_text()
    assert "{problem_description}" in (submission / "prompts/system.md").read_text()
    if variant.startswith("complete-"):
        text = (submission / "prompts/system.md").read_text()
        assert text.count("{problem_description}") == 1
        assert text.count("{query_plan?}") == 1
        assert "Use the query plan to localize." in text
        assert "bootstrap.py" not in text
        assert "Repair priorities:" not in text
        assert ("Do not run pytest" in text) == (variant == "complete-import")
    retained = build_improvement(parents, "agentless", "retained", parents / "retained")
    assert "{query_plan?}" in (retained / "prompts/system.md").read_text()
    assert "{problem_description}" in (retained / "prompts/system.md").read_text()


@pytest.mark.parametrize("variant", ["complete-import", "complete-test"])
def test_complete_policy_preserves_navigation_without_an_unavailable_helper(
    parents: Path, variant: str
) -> None:
    parent = next((parents / "experiments").glob(f"*_{PARENTS['swe-agent']:03d}_*"))
    original = parent / "config/submission"
    prompt = original / "prompts/system.md"
    prompt.write_text(
        "Use bounded navigation and exact block editing. "
        "After an old_string mismatch use repair-helper replace or re-read the indicated block; "
        "do not repeat the same failed edit.\n\nExecution contract:\n" + prompt.read_text()
    )
    plan = json.loads((parent / "run.json").read_text())
    plan["candidate_sha256"] = tree_digest(original)
    (parent / "run.json").write_text(json.dumps(plan))
    result = build_improvement(parents, "swe-agent", variant, parents / "complete")
    text = (result / "prompts/system.md").read_text()
    assert "Use bounded navigation and exact block editing." in text
    assert "After an old_string mismatch re-read" in text
    assert "repair-helper" not in text
    assert not (result / "skills").exists()
