import json
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses import candidates
from scripts.runtime.research_state import tree_digest


@pytest.fixture
def source_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        candidates.subprocess,
        "check_output",
        lambda args, **kwargs: "a" * 40 + "\n" if "rev-parse" in args else "",
    )
    source = tmp_path / "data/harness_sources/agentless"
    for relative, content in {
        "LICENSE": "Synthetic permissive license fixture\n",
        "agentless/fl/FL.py": (
            "class LLMFL:\n"
            "    obtain_relevant_files_prompt = 'Files {problem_statement} {structure}'\n"
            "    obtain_relevant_code_combine_top_n_prompt = 'Locations {problem_statement} {file_contents}'\n"
        ),
        "agentless/repair/repair.py": (
            "repair_prompt_combine_topn_cot_str_replace = 'Repair {problem_statement} {repair_relevant_file_instruction} {content}'\n"
        ),
    }.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    parent = tmp_path / "experiments/parent/config/submission"
    (parent / "configs").mkdir(parents=True)
    (parent / "configs/sampling.yaml").write_text("temperature: 0.2\n")
    (parent / "eval_config.yaml").write_text("evaluation:\n  max_time_minutes: 5\n")
    return tmp_path


def test_staged_port_preserves_budget_source_and_state_handoffs(source_root: Path) -> None:
    parent = source_root / "experiments/parent"
    submission = candidates.build_candidate(
        source_root,
        "agentless",
        parent=parent,
        output=source_root / "candidate",
        native_tools=False,
    )
    root = yaml.safe_load((submission / "agent.yaml").read_text())
    assert root["agent_class"] == "SequentialAgent"
    assert [agent["config_path"] for agent in root["sub_agents"]] == [
        f"sub_agents/{name}.yaml" for name in ("files", "locations", "repair", "validate")
    ]
    for name, key in (
        ("files", "selected_files"),
        ("locations", "selected_locations"),
        ("repair", "repair_summary"),
    ):
        text = (submission / f"sub_agents/{name}.yaml").read_text()
        assert f"output_key: {key}" in text
        assert "submit_patch" not in text
    assert "{selected_files}" in (submission / "prompts/locations.md").read_text()
    assert "{repair_summary}" in (submission / "prompts/validate.md").read_text()
    assert "submit_patch" in (submission / "sub_agents/validate.yaml").read_text()
    for relative in ("configs/sampling.yaml", "eval_config.yaml"):
        assert (submission / relative).read_bytes() == (
            parent / "config/submission" / relative
        ).read_bytes()
    provenance = json.loads((submission.parent / "candidate_source.json").read_text())
    assert provenance["candidate_sha256"] == tree_digest(submission)
    assert len(provenance["source_files_sha256"]) == 3
    assert not (submission / "upstream").exists()
    assert "not native" in provenance["compatibility_limitations"][0]
    assert candidates.registration(submission)["completion_decision"] == "inconclusive"


def test_builder_refuses_overwrite_and_dirty_upstream(
    source_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = source_root / "candidate"
    output.mkdir()
    with pytest.raises(FileExistsError):
        candidates.build_candidate(
            source_root, "agentless", parent=source_root / "experiments/parent", output=output
        )
    monkeypatch.setattr(candidates.subprocess, "check_output", lambda *args, **kwargs: "changed\n")
    with pytest.raises(ValueError, match="clean"):
        candidates.build_candidate(
            source_root, "agentless", parent=source_root / "experiments/parent", output=output
        )


def test_official_policy_removes_only_adapters_and_uses_common_settings(source_root: Path) -> None:
    source = source_root / "data/sample_submission"
    contents = {
        "agent.yaml": "name: official\nadapter: main_lora\ninstruction: !include prompts/system.md\n",
        "sub_agents/code_analyzer.yaml": "name: analyzer\nadapter: tool_lora\ninstruction: !include ../prompts/analyzer.md\n",
        "prompts/system.md": "Literal official root policy\n",
        "prompts/analyzer.md": "Literal official analyzer policy\n",
        "configs/sampling.yaml": "temperature: 0.0\n",
        "eval_config.yaml": "evaluation:\n  max_time_minutes: 30\n",
    }
    for relative, content in contents.items():
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    parent = source_root / "experiments/parent"
    submission = candidates.build_candidate(
        source_root,
        "official-policy-no-lora",
        parent=parent,
        output=source_root / "candidate",
    )
    for relative in ("agent.yaml", "sub_agents/code_analyzer.yaml"):
        expected = (
            "\n".join(
                line for line in contents[relative].splitlines() if not line.startswith("adapter:")
            )
            + "\n"
        )
        assert (submission / relative).read_text() == expected
    for relative in ("prompts/system.md", "prompts/analyzer.md"):
        assert (submission / relative).read_bytes() == (source / relative).read_bytes()
    for relative in ("configs/sampling.yaml", "eval_config.yaml"):
        assert (submission / relative).read_bytes() == (
            parent / "config/submission" / relative
        ).read_bytes()
    provenance = json.loads((submission.parent / "candidate_source.json").read_text())
    assert provenance["source_commit"] is None
    assert len(provenance["source_pin"]) == 64
    assert "not the unmodified" in provenance["compatibility_limitations"][0]
