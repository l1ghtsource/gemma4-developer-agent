import json
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.alpha_candidates import (
    VARIANTS,
    build_alpha,
    completed_source,
    reallocate_candidate,
)
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def ancestor(tmp_path: Path) -> Path:
    run = tmp_path / "experiments/ancestor"
    source = run / "config"
    submission = source / "submission"
    (submission / "prompts").mkdir(parents=True)
    (submission / "agent.yaml").write_text("frozen original tool definitions\n")
    (submission / "prompts/system.md").write_text(
        "about 4.5 minutes and 45 tool calls\n"
        "## Budget: 40 tool calls, 4 minutes\n"
        "at most 40 tool calls and 4 minutes\n"
    )
    digest = tree_digest(submission)
    (source / "candidate_source.json").write_text(
        json.dumps({"method": "baseline", "variant": "original", "candidate_sha256": digest})
    )
    (run / "run.json").write_text(
        json.dumps(
            {
                "method": "baseline",
                "variant": "original",
                "candidate_sha256": digest,
                "eval_protocol": "external_dev",
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    return run


@pytest.mark.parametrize("defect", ["partial", "protected", "mutation"])
def test_ancestry_rejects_unfinished_protected_or_changed_evidence(
    ancestor: Path, defect: str
) -> None:
    if defect == "partial":
        (ancestor / "metrics.json").write_text(
            json.dumps({"status": "running", "incomplete": True})
        )
    elif defect == "protected":
        path = ancestor / "run.json"
        plan = json.loads(path.read_text())
        path.write_text(json.dumps(plan | {"eval_protocol": "final_holdout"}))
    else:
        (ancestor / "config/submission/agent.yaml").write_text("changed tools")
    with pytest.raises(ValueError, match=r"complete run|development feedback|package changed"):
        completed_source(ancestor)


@pytest.mark.parametrize("variant", VARIANTS)
def test_alpha_preserves_ancestry_and_excludes_evaluator_inputs(
    ancestor: Path, variant: str
) -> None:
    before = tree_hashes(ancestor)
    submission = build_alpha(variant, ancestor.parent / variant, [ancestor])
    assert tree_hashes(ancestor) == before
    assert set(tree_hashes(submission)) == {
        "agent.yaml",
        "prompts/system.md",
        "configs/sampling.yaml",
        "eval_config.yaml",
    }
    metadata = json.loads((submission.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(submission)
    assert metadata["source_references"][0]["experiment"] == ancestor.name
    prompt = (submission / "prompts/system.md").read_text()
    assert "{problem_description}" not in prompt
    assert "240 seconds" in prompt
    assert "360 seconds" in prompt
    if variant == "test":
        assert "tail command does not mean" in prompt
    sampling = yaml.safe_load((submission / "configs/sampling.yaml").read_text())
    assert sampling == metadata["sampling"]


def test_budget_fork_keeps_tools_and_updates_both_budget_phrases(ancestor: Path) -> None:
    source = ancestor / "config"
    before = tree_hashes(source)
    original = (source / "submission/agent.yaml").read_bytes()
    submission = reallocate_candidate(
        source, ancestor.parent / "control", "control360", parent_exp=ancestor.name
    )
    assert tree_hashes(source) == before
    assert (submission / "agent.yaml").read_bytes() == original
    prompt = (submission / "prompts/system.md").read_text()
    assert "4 minutes" not in prompt
    assert "4.5 minutes" not in prompt
    assert prompt.count("6 minutes") == 3
    budgets = yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
    assert budgets == {
        "max_time_minutes": 6.0,
        "max_tool_calls": 40,
        "max_turns": 60,
        "timeout_seconds": 60,
    }
