import json
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.alpha_candidates import BASELINE_IMPORT_CHECK
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from gemma4_agent.harnesses.patch_review import (
    REVIEW_SAMPLING,
    REVIEW_TRIGGERS,
    build_patch_review_fork,
)
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def review_parent(tmp_path: Path) -> Path:
    run = tmp_path / "baseline"
    source = run / "config/submission"
    (source / "prompts").mkdir(parents=True)
    (source / "configs").mkdir()
    (source / "agent.yaml").write_text(
        "name: repair\nmodel: gemma-4-31b-it-qat-w4a16-ct\n"
        "instruction: !include prompts/system.md\ntools:\n  - read_file\n"
        "  - edit_file\n  - run_command\n  - submit_patch\n"
        "generate_content_config: !include configs/sampling.yaml\n"
    )
    (source / "prompts/system.md").write_text(BASELINE_IMPORT_CHECK)
    (source / "configs/sampling.yaml").write_text("temperature: 0.2\nmax_output_tokens: 8192\n")
    (source / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": EVALUATION_BUDGETS["six-minute"]})
    )
    plan = {"method": "baseline", "variant": "control360", "eval_protocol": "external_dev"}
    plan["candidate_sha256"] = tree_digest(source)
    (run / "run.json").write_text(json.dumps(plan))
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    (source.parent / "candidate_source.json").write_text(json.dumps(plan | {"sampling": {}}))
    return run


@pytest.mark.parametrize("mode", REVIEW_TRIGGERS)
def test_review_keeps_solver_bytes_and_restricts_fresh_context_tools(
    review_parent: Path, mode: str
) -> None:
    before = tree_hashes(review_parent)
    source = review_parent / "config/submission"
    output = review_parent.parent / mode
    result = build_patch_review_fork(review_parent, output, mode, mode=mode)
    assert tree_hashes(review_parent) == before
    for relative in ("eval_config.yaml", "configs/sampling.yaml"):
        assert (result / relative).read_bytes() == (source / relative).read_bytes()
    node = yaml.compose((result / "agent.yaml").read_text())
    assert isinstance(node, yaml.MappingNode)
    fields = {key.value: value for key, value in node.value}
    tools = fields["tools"]
    assert isinstance(tools, yaml.SequenceNode)
    assert [item.value for item in tools.value[:-1]] == [
        "read_file",
        "edit_file",
        "run_command",
        "submit_patch",
    ]
    assert isinstance(tools.value[-1], yaml.MappingNode)
    review = yaml.compose((result / "sub_agents/review.yaml").read_text())
    assert isinstance(review, yaml.MappingNode)
    review_fields = {key.value: value for key, value in review.value}
    assert review_fields["include_contents"].value == "none"
    assert [item.value for item in review_fields["tools"].value] == ["get_status", "read_file"]
    prompt = (result / "prompts/system.md").read_text()
    assert prompt.startswith(BASELINE_IMPORT_CHECK)
    assert REVIEW_TRIGGERS[mode] in prompt
    assert (result / "prompts/review.md").read_text().count("{problem_description}") == 1
    metadata = json.loads((output / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(result)
    assert metadata["stage_sampling"] == {"review_patch": REVIEW_SAMPLING}
    assert metadata["source_references"][0]["experiment"] == review_parent.name
    assert metadata["compatibility_requirements"]["independent_review"] is True


@pytest.mark.parametrize(
    "defect",
    [
        "partial",
        "protected",
        "mutated",
        "staged",
        "skills",
        "verify",
        "budget",
        "repeated",
        "inline_instruction",
        "existing_tool",
    ],
)
def test_review_rejects_ineligible_ancestry_before_copying(
    review_parent: Path, defect: str
) -> None:
    source = review_parent / "config/submission"
    if defect == "partial":
        (review_parent / "metrics.json").write_text(json.dumps({"status": "running"}))
    elif defect == "protected":
        path = review_parent / "run.json"
        path.write_text(
            json.dumps(json.loads(path.read_text()) | {"eval_protocol": "external_blind"})
        )
    elif defect == "mutated":
        (source / "agent.yaml").write_text("changed\n")
    else:
        path = source / "agent.yaml"
        text = path.read_text()
        if defect == "staged":
            text += "sub_agents: []\n"
        elif defect == "skills":
            text += "skills: []\n"
        elif defect == "verify":
            (source / "prompts/system.md").write_text("Different route\n")
        elif defect == "budget":
            (source / "eval_config.yaml").write_text("evaluation: {}\n")
        elif defect == "repeated":
            (source / "prompts/system.md").write_text(BASELINE_IMPORT_CHECK + "review_patch")
        elif defect == "inline_instruction":
            text = text.replace("!include prompts/system.md", "Inline instruction")
        elif defect == "existing_tool":
            text = text.replace(
                "  - read_file", "  - agent_tool: {config_path: sub_agents/other.yaml}"
            )
        path.write_text(text)
        plan_path = review_parent / "run.json"
        plan_path.write_text(
            json.dumps(
                json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(source)}
            )
        )
    output = review_parent.parent / "descendant"
    with pytest.raises(
        ValueError, match=r"complete run|development feedback|package changed|root six-minute"
    ):
        build_patch_review_fork(review_parent, output, "new", mode="required")
    assert not output.exists()


def test_review_rejects_unknown_trigger_without_creating_output(review_parent: Path) -> None:
    output = review_parent.parent / "bad"
    with pytest.raises(ValueError, match="Unknown patch review mode"):
        build_patch_review_fork(review_parent, output, "bad", mode="unknown")
    assert not output.exists()
