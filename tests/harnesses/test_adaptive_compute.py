import json
import re
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.adaptive_compute import (
    EXPERT_MODES,
    EXPERT_PROFILES,
    build_adaptive_compute_fork,
)
from gemma4_agent.harnesses.alpha_candidates import BASELINE_IMPORT_CHECK
from gemma4_agent.harnesses.candidates import BASIC_TOOLS
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from gemma4_agent.harnesses.staged_systems import build_staged_system
from scripts.runtime.research_state import tree_digest, tree_hashes


@pytest.fixture
def adaptive_parent(tmp_path: Path) -> Path:
    run = tmp_path / "baseline"
    source = run / "config/submission"
    (source / "prompts").mkdir(parents=True)
    (source / "configs").mkdir()
    (source / "agent.yaml").write_text(
        "name: repair\ninstruction: !include prompts/system.md\n"
        "generate_content_config: !include configs/sampling.yaml\n"
        + yaml.safe_dump({"tools": BASIC_TOOLS})
    )
    (source / "prompts/system.md").write_text(BASELINE_IMPORT_CHECK)
    (source / "configs/sampling.yaml").write_text("max_output_tokens: 8192\n")
    (source / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": EVALUATION_BUDGETS["six-minute"]})
    )
    plan = {
        "method": "baseline",
        "variant": "control360",
        "eval_protocol": "external_dev",
        "candidate_sha256": tree_digest(source),
    }
    (run / "run.json").write_text(json.dumps(plan))
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    (source.parent / "candidate_source.json").write_text(
        json.dumps(
            plan
            | {
                "sampling": {
                    "temperature": 0.2,
                    "top_p": 0.95,
                    "max_output_tokens": 8192,
                    "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
                }
            }
        )
    )
    return run


@pytest.mark.parametrize("mode", EXPERT_MODES)
@pytest.mark.parametrize("profile", EXPERT_PROFILES)
def test_adaptive_system_preserves_shared_caps_and_declares_actual_role_contract(
    adaptive_parent: Path, mode: str, profile: str
) -> None:
    before = tree_hashes(adaptive_parent)
    output = adaptive_parent.parent / (mode + profile)
    source = adaptive_parent / "config/submission"
    result = build_adaptive_compute_fork(
        adaptive_parent, output, "test", mode=mode, profile=profile
    )
    assert tree_hashes(adaptive_parent) == before
    assert (result / "eval_config.yaml").read_bytes() == (source / "eval_config.yaml").read_bytes()
    root = yaml.compose((result / "agent.yaml").read_text())
    assert isinstance(root, yaml.MappingNode)
    fields = {key.value: value for key, value in root.value}
    assert [tool.value for tool in fields["tools"].value[:-1]] == BASIC_TOOLS
    assert fields["tools"].value[-1].value[0][0].value == "agent_tool"
    expert = yaml.compose((result / "sub_agents/expert.yaml").read_text())
    assert isinstance(expert, yaml.MappingNode)
    child = {key.value: value for key, value in expert.value}
    assert child["include_contents"].value == "none"
    assert [tool.value for tool in child["tools"].value] == (
        ["read_file", "get_status"] if mode == "analyze" else BASIC_TOOLS[:-1]
    )
    assert "submit_patch" not in [tool.value for tool in child["tools"].value]
    assert (result / "prompts/expert.md").read_text().count("{problem_description}") == 1
    metadata = json.loads((output / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(result)
    assert metadata["sampling"]["max_output_tokens"] == 4096
    assert metadata["sampling"]["thinking_config"]["thinking_budget"] == 1024
    sampling = metadata["stage_sampling"]["source_expert"]
    assert (
        sampling["max_output_tokens"],
        sampling["thinking_config"]["thinking_budget"],
    ) == EXPERT_PROFILES[profile]
    assert metadata["compatibility_requirements"] == {"adaptive_expert": mode}


@pytest.mark.parametrize(
    "defect", ["partial", "protected", "mutated", "method", "stage", "include", "budget", "policy"]
)
def test_adaptive_system_rejects_invalid_parent_before_copy(
    adaptive_parent: Path, defect: str
) -> None:
    source = adaptive_parent / "config/submission"
    plan_path = adaptive_parent / "run.json"
    plan = json.loads(plan_path.read_text())
    if defect == "partial":
        (adaptive_parent / "metrics.json").write_text(json.dumps({"status": "running"}))
    elif defect == "protected":
        plan["eval_protocol"] = "external_blind"
    elif defect == "mutated":
        (source / "agent.yaml").write_text("changed")
    elif defect == "method":
        plan["method"] = "agentless"
    elif defect == "stage":
        (source / "sub_agents").mkdir()
    elif defect == "include":
        path = source / "agent.yaml"
        path.write_text(path.read_text().replace("!include prompts/system.md", "Inline"))
    elif defect == "budget":
        (source / "eval_config.yaml").write_text("evaluation: {}\n")
    elif defect == "policy":
        (source / "prompts/system.md").write_text("Different verification policy")
    if defect != "mutated":
        plan["candidate_sha256"] = tree_digest(source)
    plan_path.write_text(json.dumps(plan))
    output = adaptive_parent.parent / "rejected"
    with pytest.raises(
        ValueError, match=r"complete run|development feedback|package changed|root six-minute"
    ):
        build_adaptive_compute_fork(adaptive_parent, output, "bad", mode="repair", profile="deep")
    assert not output.exists()


@pytest.mark.parametrize(("mode", "profile"), [("other", "deep"), ("repair", "other")])
def test_unknown_expert_contract_does_not_create_output(
    adaptive_parent: Path, mode: str, profile: str
) -> None:
    output = adaptive_parent.parent / "bad"
    with pytest.raises(ValueError, match="Unknown expert"):
        build_adaptive_compute_fork(adaptive_parent, output, "bad", mode=mode, profile=profile)
    assert not output.exists()


@pytest.mark.parametrize(
    ("family", "mode", "profile"),
    [
        ("review", "required", "medium"),
        ("review", "conditional", "medium"),
        ("expert", "analyze", "medium"),
        ("expert", "analyze", "deep"),
        ("expert", "repair", "medium"),
        ("expert", "repair", "deep"),
    ],
)
def test_staged_system_enforces_phase_order_and_separates_final_submission(
    adaptive_parent: Path, family: str, mode: str, profile: str
) -> None:
    output = adaptive_parent.parent / "staged"
    package = build_staged_system(
        adaptive_parent, output, "staged", family=family, mode=mode, profile=profile
    )
    root = yaml.safe_load((package / "agent.yaml").read_text())
    assert root["agent_class"] == "SequentialAgent"
    names = [Path(stage["config_path"]).stem for stage in root["sub_agents"]]
    assert names == (
        ["implement", "review_patch", "finalize"]
        if family == "review"
        else ["source_expert", "finalize"]
    )
    report_keys = set()
    for name in names:
        node = yaml.compose((package / f"sub_agents/{name}.yaml").read_text())
        assert isinstance(node, yaml.MappingNode)
        fields = {key.value: value for key, value in node.value}
        assert fields["include_contents"].value == "none"
        tools = [tool.value for tool in fields["tools"].value]
        assert ("submit_patch" in tools) == (name == "finalize")
        assert (package / f"prompts/{name}.md").read_text().count("{problem_description}") == (
            0 if name == names[0] else 1
        )
        if name != "finalize":
            assert "output_key" in fields
            report_keys.add(fields["output_key"].value)
    for name in names[1:]:
        prompt = (package / f"prompts/{name}.md").read_text()
        variables = dict(re.findall(r"\{([a-zA-Z_]\w*)(\?)?\}", prompt))
        assert variables["problem_description"] == ""
        assert all(variables[key] == "?" for key in variables.keys() & report_keys)
        assert {key for key, optional in variables.items() if not optional} == {
            "problem_description"
        }
    assert "patch_size" in (package / "prompts/finalize.md").read_text()
    assert not (package / "prompts/system.md").exists()
    metadata = json.loads((output / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(package)
    assert metadata["compatibility_requirements"] == {
        "staged_source_work": family,
        "mode": mode,
        "single_stage_issue": True,
    }
