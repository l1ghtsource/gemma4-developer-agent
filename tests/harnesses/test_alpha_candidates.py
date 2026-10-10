import json
from pathlib import Path

import pytest
import yaml

from gemma4_agent.harnesses.alpha_candidates import (
    ADAPTIVE,
    BASELINE_BEHAVIOR_CHECK,
    BASELINE_EDIT,
    BASELINE_EDIT_FIRST,
    BASELINE_IMPORT_CHECK,
    BASELINE_INLINE_CHECK,
    BASELINE_INLINE_ONLY_CHECK,
    BASELINE_SHELL_EDIT,
    BASELINE_VERIFICATION_REPLACEMENTS,
    CONDITIONAL_FINISH,
    FILTERED_FINISH,
    IMPORT,
    LITERAL_EDITS,
    ORIGINAL_FINISH,
    PAYLOAD_BLOCK,
    SHELL_EDITS,
    TOOL_ARGUMENTS,
    VARIANTS,
    build_alpha,
    build_baseline_check_route_fork,
    build_baseline_inline_fork,
    build_baseline_verification_fork,
    build_boundary_fork,
    build_finish_fork,
    build_generation_fork,
    build_literal_edit_fork,
    build_payload_fork,
    build_temperature_fork,
    build_thought_history_fork,
    build_tool_argument_fork,
    build_verification_fork,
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
    (submission / "configs").mkdir()
    sampling = {
        "temperature": 0.2,
        "top_p": 0.95,
        "max_output_tokens": 8192,
        "thinking_config": {"thinking_budget": 4096, "include_thoughts": True},
    }
    (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling))
    (submission / "prompts/system.md").write_text(
        "about 4.5 minutes and 45 tool calls\n"
        "## Budget: 40 tool calls, 4 minutes\n"
        "at most 40 tool calls and 4 minutes\n"
    )
    digest = tree_digest(submission)
    (source / "candidate_source.json").write_text(
        json.dumps(
            {
                "method": "baseline",
                "variant": "original",
                "candidate_sha256": digest,
                "sampling": sampling,
            }
        )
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


def test_generation_fork_preserves_source_and_changes_only_allowances(ancestor: Path) -> None:
    source = ancestor / "config"
    before = tree_hashes(source)
    submission = build_generation_fork(
        ancestor,
        ancestor.parent / "generation",
        "compact360",
        max_output_tokens=4096,
        thinking_budget=1024,
    )
    assert tree_hashes(source) == before
    assert (submission / "agent.yaml").read_bytes() == (
        source / "submission/agent.yaml"
    ).read_bytes()
    metadata = json.loads((submission.parent / "candidate_source.json").read_text())
    sampling = yaml.safe_load((submission / "configs/sampling.yaml").read_text())
    assert sampling == metadata["sampling"]
    assert sampling["temperature"] == 0.2
    assert sampling["top_p"] == 0.95
    assert sampling["thinking_config"] == {"thinking_budget": 1024, "include_thoughts": True}
    assert sampling["max_output_tokens"] == 4096
    assert metadata["generation_parent_sampling"]["max_output_tokens"] == 8192
    assert metadata["source_references"][0]["candidate_sha256"] == tree_digest(
        source / "submission"
    )
    assert metadata["candidate_sha256"] == tree_digest(submission)


@pytest.mark.parametrize(("output", "thinking"), [(0, 0), (9000, 1024), (4096, 4096), (8192, 5000)])
def test_generation_fork_rejects_increased_or_answer_exhausting_allowances(
    ancestor: Path, output: int, thinking: int
) -> None:
    destination = ancestor.parent / "generation"
    with pytest.raises(ValueError, match=r"reduce output|thinking allowance"):
        build_generation_fork(
            ancestor,
            destination,
            "invalid",
            max_output_tokens=output,
            thinking_budget=thinking,
        )
    assert not destination.exists()


def test_generation_fork_rejects_multiple_stage_sampling(ancestor: Path) -> None:
    path = ancestor / "config/candidate_source.json"
    metadata = json.loads(path.read_text())
    path.write_text(json.dumps(metadata | {"stage_sampling": {"solver": metadata["sampling"]}}))
    with pytest.raises(ValueError, match="one recorded root"):
        build_generation_fork(
            ancestor,
            ancestor.parent / "generation",
            "invalid",
            max_output_tokens=4096,
            thinking_budget=1024,
        )


@pytest.fixture
def temperature_ancestor(argument_ancestor: Path) -> Path:
    source = argument_ancestor / "config/submission"
    agent_path = source / "agent.yaml"
    agent_path.write_text(
        agent_path.read_text() + "generate_content_config: !include configs/sampling.yaml\n"
    )
    for path in [argument_ancestor / "run.json", source.parent / "candidate_source.json"]:
        data = json.loads(path.read_text())
        path.write_text(json.dumps(data | {"candidate_sha256": tree_digest(source)}))
    return argument_ancestor


@pytest.mark.parametrize("temperature", [0.0, 0.1])
@pytest.mark.parametrize("explicit_class", [False, True])
def test_temperature_fork_changes_only_root_temperature(
    temperature_ancestor: Path, temperature: float, explicit_class: bool
) -> None:
    original = temperature_ancestor / "config/submission"
    if explicit_class:
        agent_path = original / "agent.yaml"
        agent_path.write_text("agent_class: LlmAgent\n" + agent_path.read_text())
        plan_path = temperature_ancestor / "run.json"
        plan = json.loads(plan_path.read_text())
        plan_path.write_text(json.dumps(plan | {"candidate_sha256": tree_digest(original)}))
    before = tree_hashes(temperature_ancestor)
    descendant = build_temperature_fork(
        temperature_ancestor,
        temperature_ancestor.parent / "temperature",
        "greedy360",
        temperature=temperature,
    )
    assert tree_hashes(temperature_ancestor) == before
    old_files = tree_hashes(original)
    new_files = tree_hashes(descendant)
    assert old_files.keys() == new_files.keys()
    assert [p for p in old_files if old_files[p] != new_files[p]] == ["configs/sampling.yaml"]
    sampling = yaml.safe_load((descendant / "configs/sampling.yaml").read_text())
    parent_sampling = yaml.safe_load((original / "configs/sampling.yaml").read_text())
    assert sampling == parent_sampling | {"temperature": temperature}
    metadata = json.loads((descendant.parent / "candidate_source.json").read_text())
    assert metadata["sampling"] == sampling
    assert metadata["temperature_parent_sampling"] == parent_sampling
    assert metadata["candidate_sha256"] == tree_digest(descendant)


def test_thought_history_fork_keeps_reasoning_capacity_and_all_other_inputs(
    temperature_ancestor: Path,
) -> None:
    original = temperature_ancestor / "config/submission"
    before = tree_hashes(temperature_ancestor)
    descendant = build_thought_history_fork(
        temperature_ancestor, temperature_ancestor.parent / "hidden", "hidden-thoughts360"
    )
    assert tree_hashes(temperature_ancestor) == before
    old_files, new_files = tree_hashes(original), tree_hashes(descendant)
    assert old_files.keys() == new_files.keys()
    assert [p for p in old_files if old_files[p] != new_files[p]] == ["configs/sampling.yaml"]
    parent_sampling = yaml.safe_load((original / "configs/sampling.yaml").read_text())
    sampling = yaml.safe_load((descendant / "configs/sampling.yaml").read_text())
    assert sampling == parent_sampling | {
        "thinking_config": parent_sampling["thinking_config"] | {"include_thoughts": False}
    }
    metadata = json.loads((descendant.parent / "candidate_source.json").read_text())
    assert metadata["sampling"] == sampling
    assert metadata["thought_history_parent_sampling"] == parent_sampling
    assert metadata["candidate_sha256"] == tree_digest(descendant)
    assert metadata["compatibility_requirements"]["thought_history_omitted"] == {
        "thinking_budget": parent_sampling["thinking_config"]["thinking_budget"]
    }
    assert metadata["compatibility_requirements"]["single_stage_issue"] is True


@pytest.mark.parametrize("defect", ["stage", "metadata", "disabled", "hidden", "class"])
def test_thought_history_fork_rejects_ambiguous_or_unchanged_inputs(
    temperature_ancestor: Path, defect: str
) -> None:
    source = temperature_ancestor / "config"
    sampling_path = source / "submission/configs/sampling.yaml"
    sampling = yaml.safe_load(sampling_path.read_text())
    metadata_path = source / "candidate_source.json"
    metadata = json.loads(metadata_path.read_text())
    if defect == "stage":
        metadata["stage_sampling"] = {"repair": metadata["sampling"]}
    elif defect == "metadata":
        metadata["sampling"]["temperature"] = 0.5
    elif defect == "class":
        agent_path = source / "submission/agent.yaml"
        agent_path.write_text("agent_class: SequentialAgent\n" + agent_path.read_text())
    else:
        sampling["thinking_config"][
            "thinking_budget" if defect == "disabled" else "include_thoughts"
        ] = 0 if defect == "disabled" else False
        sampling_path.write_text(yaml.safe_dump(sampling))
        metadata["sampling"] = sampling
    metadata_path.write_text(json.dumps(metadata))
    plan_path = temperature_ancestor / "run.json"
    plan = json.loads(plan_path.read_text())
    plan_path.write_text(
        json.dumps(plan | {"candidate_sha256": tree_digest(source / "submission")})
    )
    output = temperature_ancestor.parent / "rejected"
    with pytest.raises(ValueError, match="one recorded root with enabled positive thinking"):
        build_thought_history_fork(temperature_ancestor, output, "rejected")
    assert not output.exists()


@pytest.mark.parametrize("temperature", [-0.1, 0.2, 0.3, float("nan"), float("inf")])
def test_temperature_fork_rejects_invalid_or_unchanged_temperature(
    temperature_ancestor: Path, temperature: float
) -> None:
    destination = temperature_ancestor.parent / "invalid"
    with pytest.raises(ValueError, match="strictly lower"):
        build_temperature_fork(
            temperature_ancestor, destination, "invalid", temperature=temperature
        )
    assert not destination.exists()


@pytest.mark.parametrize("defect", ["metadata", "stage", "class", "sampling_path"])
def test_temperature_fork_rejects_ambiguous_sampling_before_copying(
    temperature_ancestor: Path, defect: str
) -> None:
    source = temperature_ancestor / "config"
    metadata_path = source / "candidate_source.json"
    metadata = json.loads(metadata_path.read_text())
    agent_path = source / "submission/agent.yaml"
    if defect == "metadata":
        metadata["sampling"]["temperature"] = 0.3
    elif defect == "stage":
        metadata["stage_sampling"] = {"repair": metadata["sampling"]}
    elif defect == "class":
        agent_path.write_text("agent_class: SequentialAgent\n" + agent_path.read_text())
    else:
        agent_path.write_text(agent_path.read_text().replace("configs/sampling.yaml", "other.yaml"))
    metadata_path.write_text(json.dumps(metadata))
    plan_path = temperature_ancestor / "run.json"
    plan = json.loads(plan_path.read_text())
    plan_path.write_text(
        json.dumps(plan | {"candidate_sha256": tree_digest(source / "submission")})
    )
    destination = temperature_ancestor.parent / "invalid"
    with pytest.raises(ValueError, match="one recorded root"):
        build_temperature_fork(temperature_ancestor, destination, "invalid", temperature=0.0)
    assert not destination.exists()


def test_boundary_fork_preserves_non_prompt_bytes_and_source(ancestor: Path) -> None:
    run = ancestor.parent / "alpha"
    candidate = build_alpha("contract", run / "config", [ancestor])
    metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
    (run / "run.json").write_text(
        json.dumps(
            {
                "eval_protocol": "external_dev",
                "method": "alpha-agent",
                "variant": "contract",
                "candidate_sha256": metadata["candidate_sha256"],
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    before = tree_hashes(run)
    descendant = build_boundary_fork(run, run.parent / "boundary", "boundaries360")
    assert tree_hashes(run) == before
    original_files = tree_hashes(candidate)
    changed_files = tree_hashes(descendant)
    assert original_files.keys() == changed_files.keys()
    assert [p for p in original_files if original_files[p] != changed_files[p]] == [
        "prompts/system.md"
    ]
    text = (descendant / "prompts/system.md").read_text()
    assert "override priority" in text
    assert "canonical public types" in text
    assert "Do not run tests, reproducers or inline assertions" in text
    meta = json.loads((descendant.parent / "candidate_source.json").read_text())
    assert meta["sampling"] == metadata["sampling"]
    assert meta["candidate_sha256"] == tree_digest(descendant)


def test_boundary_fork_rejects_another_family(ancestor: Path) -> None:
    with pytest.raises(ValueError, match="completed alpha policy"):
        build_boundary_fork(ancestor, ancestor.parent / "boundary", "invalid")


@pytest.fixture
def alpha_ancestor(ancestor: Path) -> Path:
    run = ancestor.parent / "finish-source"
    candidate = build_alpha("contract", run / "config", [ancestor])
    (run / "run.json").write_text(
        json.dumps(
            {
                "eval_protocol": "external_dev",
                "method": "alpha-agent",
                "variant": "contract",
                "candidate_sha256": tree_digest(candidate),
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    return run


def test_finish_fork_preserves_solver_and_separates_empty_patch(alpha_ancestor: Path) -> None:
    before = tree_hashes(alpha_ancestor)
    original = alpha_ancestor / "config/submission"
    candidate = build_finish_fork(
        alpha_ancestor, alpha_ancestor.parent / "finish", "filtered-finish360"
    )
    assert tree_hashes(alpha_ancestor) == before
    old_files, new_files = tree_hashes(original), tree_hashes(candidate)
    assert old_files.keys() == new_files.keys()
    assert [p for p in old_files if old_files[p] != new_files[p]] == ["prompts/system.md"]
    text = (candidate / "prompts/system.md").read_text()
    assert (
        text.replace(FILTERED_FINISH + "\n", "", 1).replace(CONDITIONAL_FINISH, ORIGINAL_FINISH, 1)
        == (original / "prompts/system.md").read_text()
    )
    assert "patch_size greater than zero" in text
    assert "If patch_size is zero" in text
    metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(candidate)
    assert metadata["source_references"][0]["experiment"] == alpha_ancestor.name


@pytest.mark.parametrize("defect", ["stage", "budget", "marker", "duplicate"])
def test_finish_fork_rejects_incompatible_or_repeated_changes(
    alpha_ancestor: Path, defect: str
) -> None:
    source = alpha_ancestor / "config"
    if defect == "stage":
        path = source / "candidate_source.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"stage_sampling": {"x": {}}}))
    elif defect == "budget":
        (source / "submission/eval_config.yaml").write_text("evaluation: {}\n")
    else:
        path = source / "submission/prompts/system.md"
        text = path.read_text()
        path.write_text(text + FILTERED_FINISH if defect == "duplicate" else "Other policy.\n")
    path = alpha_ancestor / "run.json"
    plan = json.loads(path.read_text())
    path.write_text(json.dumps(plan | {"candidate_sha256": tree_digest(source / "submission")}))
    output = alpha_ancestor.parent / "invalid-finish"
    with pytest.raises(ValueError, match=r"budget profile|termination section"):
        build_finish_fork(alpha_ancestor, output, "invalid")
    assert not output.exists()


def test_finish_fork_rejects_another_family(ancestor: Path) -> None:
    with pytest.raises(ValueError, match="completed alpha policy"):
        build_finish_fork(ancestor, ancestor.parent / "invalid-finish", "invalid")


def test_verification_fork_preserves_non_verification_bytes(alpha_ancestor: Path) -> None:
    before = tree_hashes(alpha_ancestor)
    original = alpha_ancestor / "config/submission"
    candidate = build_verification_fork(
        alpha_ancestor, alpha_ancestor.parent / "behavior", "boundary-behavior360"
    )
    assert tree_hashes(alpha_ancestor) == before
    old_files, new_files = tree_hashes(original), tree_hashes(candidate)
    assert old_files.keys() == new_files.keys()
    assert [p for p in old_files if old_files[p] != new_files[p]] == ["prompts/system.md"]
    assert (candidate / "prompts/system.md").read_text().replace(ADAPTIVE, IMPORT, 1) == (
        original / "prompts/system.md"
    ).read_text()
    metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(candidate)
    assert metadata["source_references"][0]["experiment"] == alpha_ancestor.name


@pytest.mark.parametrize("defect", ["stage", "budget", "verification", "subagent"])
def test_verification_fork_rejects_incompatible_sources(alpha_ancestor: Path, defect: str) -> None:
    source = alpha_ancestor / "config"
    if defect == "stage":
        path = source / "candidate_source.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"stage_sampling": {"x": {}}}))
    elif defect == "budget":
        (source / "submission/eval_config.yaml").write_text("evaluation: {}\n")
    elif defect == "subagent":
        path = source / "submission/agent.yaml"
        path.write_text(path.read_text() + "sub_agents: []\n")
    else:
        path = source / "submission/prompts/system.md"
        path.write_text(path.read_text().replace(IMPORT, ADAPTIVE))
    path = alpha_ancestor / "run.json"
    plan = json.loads(path.read_text())
    path.write_text(json.dumps(plan | {"candidate_sha256": tree_digest(source / "submission")}))
    output = alpha_ancestor.parent / "invalid-behavior"
    with pytest.raises(ValueError, match=r"budget profile|root import-only policy"):
        build_verification_fork(alpha_ancestor, output, "invalid")
    assert not output.exists()


def test_verification_fork_rejects_another_family(ancestor: Path) -> None:
    with pytest.raises(ValueError, match="completed alpha policy"):
        build_verification_fork(ancestor, ancestor.parent / "invalid-behavior", "invalid")


@pytest.fixture
def payload_ancestor(ancestor: Path) -> Path:
    source = reallocate_candidate(
        ancestor / "config",
        ancestor.parent / "payload-source/config",
        "control360",
        parent_exp=ancestor.name,
    )
    run = source.parent.parent
    (source / "agent.yaml").write_text("name: repair\ninstruction: !include prompts/system.md\n")
    (source / "prompts/system.md").write_text(
        "Keep the original repair policy.\n" + PAYLOAD_BLOCK + "\n"
    )
    metadata = json.loads((source.parent / "candidate_source.json").read_text())
    metadata["candidate_sha256"] = tree_digest(source)
    (source.parent / "candidate_source.json").write_text(json.dumps(metadata))
    (run / "run.json").write_text(
        json.dumps(
            {
                "eval_protocol": "external_dev",
                "method": "baseline",
                "variant": "control360",
                "candidate_sha256": metadata["candidate_sha256"],
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    return run


def test_payload_fork_changes_only_duplicate_block(payload_ancestor: Path) -> None:
    before = tree_hashes(payload_ancestor)
    source = payload_ancestor / "config/submission"
    descendant = build_payload_fork(
        payload_ancestor, payload_ancestor.parent / "payload", "single-payload360"
    )
    assert tree_hashes(payload_ancestor) == before
    original = tree_hashes(source)
    changed = tree_hashes(descendant)
    assert original.keys() == changed.keys()
    assert [p for p in original if original[p] != changed[p]] == ["prompts/system.md"]
    assert (descendant / "prompts/system.md").read_text() == (
        source / "prompts/system.md"
    ).read_text().replace(PAYLOAD_BLOCK, "", 1)
    metadata = json.loads((descendant.parent / "candidate_source.json").read_text())
    assert metadata["compatibility_requirements"]["single_user_payload"]
    assert metadata["candidate_sha256"] == tree_digest(descendant)


@pytest.mark.parametrize("defect", ["stage", "no_user", "missing", "budget"])
def test_payload_fork_rejects_incompatible_delivery(payload_ancestor: Path, defect: str) -> None:
    source = payload_ancestor / "config/submission"
    if defect == "stage":
        with (source / "agent.yaml").open("a") as file:
            file.write("sub_agents: [other]\n")
    elif defect == "no_user":
        with (source / "agent.yaml").open("a") as file:
            file.write("include_contents: none\n")
    elif defect == "missing":
        (source / "prompts/system.md").write_text("No duplicate block.\n")
    else:
        (source / "eval_config.yaml").write_text("evaluation: {}\n")
    plan = json.loads((payload_ancestor / "run.json").read_text())
    plan["candidate_sha256"] = tree_digest(source)
    (payload_ancestor / "run.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=r"root agent|instruction block|budget profile"):
        build_payload_fork(payload_ancestor, payload_ancestor.parent / "invalid", "invalid")


@pytest.fixture
def argument_ancestor(ancestor: Path) -> Path:
    source = reallocate_candidate(
        ancestor / "config",
        ancestor.parent / "argument-source/config",
        "control360",
        parent_exp=ancestor.name,
    )
    run = source.parent.parent
    (source / "agent.yaml").write_text(
        "name: repair\ninstruction: !include prompts/system.md\n"
        "tools:\n  - run_command\n  - read_file\n  - edit_file\n"
        "  - write_file\n  - submit_patch\n"
    )
    (source / "prompts/system.md").write_text("Original repair policy.\n" + BASELINE_EDIT + "\n")
    metadata = json.loads((source.parent / "candidate_source.json").read_text())
    metadata["candidate_sha256"] = tree_digest(source)
    (source.parent / "candidate_source.json").write_text(json.dumps(metadata))
    (run / "run.json").write_text(
        json.dumps(
            {
                "eval_protocol": "external_dev",
                "method": "baseline",
                "variant": "control360",
                "candidate_sha256": metadata["candidate_sha256"],
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    return run


@pytest.fixture
def baseline_import_ancestor(argument_ancestor: Path) -> Path:
    source = argument_ancestor / "config/submission"
    (source / "prompts/system.md").write_text(
        "Unchanged localization and repair policy: apply the solution, run one import check, and submit.\n\n"
        + BASELINE_IMPORT_CHECK
        + "\n### 4. Immediate Patch Submission\n"
        "- Run `git status --short; <import check>` as one command. Once the import check passes (or cannot run) and a source file you edited is listed:\n"
        "  1. Call `submit_patch` immediately.\n"
        "- After your edit: one import check, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.\n"
        "- **NEVER run pytest or unittest**, not even on a single test file: after the edit, the import check from section 3 is the only check.\n"
        "- NEVER modify tests or unrelated source.\n"
    )
    for path in [argument_ancestor / "run.json", source.parent / "candidate_source.json"]:
        metadata = json.loads(path.read_text())
        metadata["candidate_sha256"] = tree_digest(source)
        path.write_text(json.dumps(metadata))
    return argument_ancestor


@pytest.mark.parametrize("temperature", [0.0, 0.2])
def test_baseline_behavior_preserves_controls_and_all_non_prompt_bytes(
    baseline_import_ancestor: Path, temperature: float
) -> None:
    original = baseline_import_ancestor / "config/submission"
    path = original / "configs/sampling.yaml"
    sampling = yaml.safe_load(path.read_text()) | {"temperature": temperature}
    path.write_text(yaml.safe_dump(sampling))
    plan_path = baseline_import_ancestor / "run.json"
    plan = json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(original)}
    plan_path.write_text(json.dumps(plan))
    before = tree_hashes(baseline_import_ancestor)
    candidate = build_baseline_verification_fork(
        baseline_import_ancestor, baseline_import_ancestor.parent / "behavior", "behavior360"
    )
    assert tree_hashes(baseline_import_ancestor) == before
    changed = {
        name
        for name, digest in tree_hashes(candidate).items()
        if digest != tree_hashes(original)[name]
    }
    assert changed == {"prompts/system.md"}
    prompt = (candidate / "prompts/system.md").read_text()
    assert "Unchanged localization and repair policy:" in prompt
    assert "NEVER modify tests or unrelated source." in prompt
    assert "(No Tests)" not in prompt
    assert "NEVER run pytest" not in prompt
    assert "<import check>" not in prompt
    assert "one import check" not in prompt
    assert "timeout 20s" in prompt
    assert "actual exit code" in prompt
    assert "rerun the same check" in prompt
    assert "Do not install dependencies" in prompt
    metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
    assert metadata["parent_exp"] == baseline_import_ancestor.name
    assert metadata["candidate_sha256"] == tree_digest(candidate)
    assert metadata["submission_files"] == tree_hashes(candidate)
    assert metadata["source_references"][0]["candidate_sha256"] == tree_digest(original)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "include", "stage", "budget", "family"])
def test_baseline_behavior_rejects_ambiguous_or_unmatched_policy_before_copy(
    baseline_import_ancestor: Path, defect: str
) -> None:
    source = baseline_import_ancestor / "config/submission"
    if defect in {"missing", "duplicate"}:
        path = source / "prompts/system.md"
        text = path.read_text()
        path.write_text(
            text.replace(BASELINE_IMPORT_CHECK, "", 1)
            if defect == "missing"
            else text + BASELINE_IMPORT_CHECK
        )
    elif defect == "include":
        path = source / "agent.yaml"
        path.write_text(path.read_text().replace("prompts/system.md", "prompts/other.md"))
    elif defect == "stage":
        path = source.parent / "candidate_source.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"stage_sampling": {"a": {}}}))
    elif defect == "budget":
        (source / "eval_config.yaml").write_text("evaluation: {max_time_minutes: 4}\n")
    plan_path = baseline_import_ancestor / "run.json"
    plan = json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(source)}
    if defect == "family":
        plan["method"] = "alpha-agent"
    plan_path.write_text(json.dumps(plan))
    output = baseline_import_ancestor.parent / "invalid-behavior"
    with pytest.raises(ValueError, match="root six-minute baseline import policy"):
        build_baseline_verification_fork(baseline_import_ancestor, output, "invalid")
    assert not output.exists()


@pytest.fixture
def baseline_behavior_ancestor(baseline_import_ancestor: Path) -> Path:
    source = baseline_import_ancestor / "config/submission"
    path = source / "prompts/system.md"
    path.write_text(
        "## Core Objective: Fast, Minimal, and Precise Fixes\n"
        + path.read_text().replace(BASELINE_IMPORT_CHECK, BASELINE_BEHAVIOR_CHECK)
    )
    plan_path = baseline_import_ancestor / "run.json"
    plan = json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(source)}
    plan_path.write_text(json.dumps(plan))
    return baseline_import_ancestor


def test_inline_precedence_is_separate_from_the_verification_route(
    baseline_behavior_ancestor: Path,
) -> None:
    original = baseline_behavior_ancestor / "config/submission"
    before = tree_hashes(baseline_behavior_ancestor)
    inline, direct = [
        build_baseline_inline_fork(
            baseline_behavior_ancestor,
            baseline_behavior_ancestor.parent / name,
            name,
            edit_first=edit_first,
        )
        for name, edit_first in [("inline", False), ("direct", True)]
    ]
    assert tree_hashes(baseline_behavior_ancestor) == before
    for candidate in [inline, direct]:
        changed = {
            name
            for name, digest in tree_hashes(candidate).items()
            if digest != tree_hashes(original)[name]
        }
        assert changed == {"prompts/system.md"}
        prompt = (candidate / "prompts/system.md").read_text()
        assert BASELINE_BEHAVIOR_CHECK not in prompt
        assert prompt.count(BASELINE_INLINE_CHECK) == 1
        metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
        assert metadata["candidate_sha256"] == tree_digest(candidate)
        assert metadata["submission_files"] == tree_hashes(candidate)
        assert metadata["source_references"][0]["candidate_sha256"] == tree_digest(original)
    direct_text = (direct / "prompts/system.md").read_text()
    assert (
        direct_text.replace(BASELINE_EDIT_FIRST, "", 1)
        == (inline / "prompts/system.md").read_text()
    )


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "include", "stage", "budget", "family", "precedence"]
)
def test_inline_rejects_unmatched_or_already_modified_parent_before_copy(
    baseline_behavior_ancestor: Path, defect: str
) -> None:
    source = baseline_behavior_ancestor / "config/submission"
    if defect in {"missing", "duplicate", "precedence"}:
        path = source / "prompts/system.md"
        text = path.read_text()
        if defect == "missing":
            text = text.replace(BASELINE_BEHAVIOR_CHECK, "", 1)
        else:
            text += BASELINE_BEHAVIOR_CHECK if defect == "duplicate" else BASELINE_EDIT_FIRST
        path.write_text(text)
    elif defect == "include":
        path = source / "agent.yaml"
        path.write_text(path.read_text().replace("prompts/system.md", "prompts/other.md"))
    elif defect == "stage":
        path = source.parent / "candidate_source.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"stage_sampling": {"a": {}}}))
    elif defect == "budget":
        (source / "eval_config.yaml").write_text("evaluation: {max_time_minutes: 4}\n")
    plan_path = baseline_behavior_ancestor / "run.json"
    plan = json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(source)}
    if defect == "family":
        plan["method"] = "alpha-agent"
    plan_path.write_text(json.dumps(plan))
    output = baseline_behavior_ancestor.parent / "invalid-inline"
    with pytest.raises(ValueError, match="root six-minute baseline behavior policy"):
        build_baseline_inline_fork(baseline_behavior_ancestor, output, "invalid")
    assert not output.exists()


@pytest.fixture
def check_route_parent(
    baseline_import_ancestor: Path, request: pytest.FixtureRequest
) -> tuple[Path, str]:
    route = request.param
    source = baseline_import_ancestor / "config/submission"
    path = source / "prompts/system.md"
    text = "## Core Objective: Fast, Minimal, and Precise Fixes\n" + path.read_text()
    if route == "inline-only":
        for marker, replacement in BASELINE_VERIFICATION_REPLACEMENTS.items():
            text = text.replace(marker, replacement, 1)
        text = BASELINE_EDIT_FIRST + text.replace(BASELINE_BEHAVIOR_CHECK, BASELINE_INLINE_CHECK, 1)
    path.write_text(text)
    plan_path = baseline_import_ancestor / "run.json"
    plan = json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(source)}
    plan_path.write_text(json.dumps(plan))
    return baseline_import_ancestor, route


@pytest.mark.parametrize("check_route_parent", ["import-edit-first", "inline-only"], indirect=True)
def test_check_route_preserves_ancestor_and_non_prompt_bytes(
    check_route_parent: tuple[Path, str],
) -> None:
    parent, route = check_route_parent
    original = parent / "config/submission"
    before = tree_hashes(parent)
    candidate = build_baseline_check_route_fork(parent, parent.parent / "route", route, route=route)
    assert tree_hashes(parent) == before
    assert {
        p for p, digest in tree_hashes(candidate).items() if digest != tree_hashes(original)[p]
    } == {"prompts/system.md"}
    prompt = (candidate / "prompts/system.md").read_text()
    original_prompt = (original / "prompts/system.md").read_text()
    if route == "import-edit-first":
        assert prompt.replace(BASELINE_EDIT_FIRST, "", 1) == original_prompt
        assert BASELINE_IMPORT_CHECK in prompt
    else:
        assert prompt.count(BASELINE_INLINE_ONLY_CHECK) == 1
        assert "already-known relevant existing test node" not in prompt
        assert "an existing targeted test is read-only" not in prompt
        assert prompt.count(BASELINE_EDIT_FIRST) == 1
        assert "Do not run pytest or unittest." in prompt
    metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(candidate)
    assert metadata["submission_files"] == tree_hashes(candidate)
    assert metadata["check_route"] == route
    assert metadata["source_references"][0]["candidate_sha256"] == tree_digest(original)


@pytest.mark.parametrize("check_route_parent", ["import-edit-first", "inline-only"], indirect=True)
@pytest.mark.parametrize("defect", ["missing", "duplicate", "include", "budget", "family", "stage"])
def test_check_route_rejects_unmatched_parent_before_copy(
    check_route_parent: tuple[Path, str], defect: str
) -> None:
    parent, route = check_route_parent
    source = parent / "config/submission"
    if defect in {"missing", "duplicate"}:
        path = source / "prompts/system.md"
        marker = BASELINE_IMPORT_CHECK if route == "import-edit-first" else BASELINE_INLINE_CHECK
        text = path.read_text()
        path.write_text(text.replace(marker, "", 1) if defect == "missing" else text + marker)
    elif defect == "include":
        path = source / "agent.yaml"
        path.write_text(path.read_text().replace("prompts/system.md", "prompts/other.md"))
    elif defect == "budget":
        (source / "eval_config.yaml").write_text("evaluation: {max_time_minutes: 4}\n")
    elif defect == "stage":
        path = source.parent / "candidate_source.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"stage_sampling": {"a": {}}}))
    plan_path = parent / "run.json"
    plan = json.loads(plan_path.read_text()) | {"candidate_sha256": tree_digest(source)}
    if defect == "family":
        plan["method"] = "alpha-agent"
    plan_path.write_text(json.dumps(plan))
    output = parent.parent / "invalid-route"
    with pytest.raises(ValueError, match="matching root six-minute baseline policy"):
        build_baseline_check_route_fork(parent, output, "invalid", route=route)
    assert not output.exists()


def test_check_route_rejects_unknown_route_without_creating_output(tmp_path: Path) -> None:
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Unknown baseline check route"):
        build_baseline_check_route_fork(tmp_path / "missing", output, "invalid", route="other")
    assert not output.exists()


@pytest.mark.parametrize("shell_edits", [False, True])
def test_tool_arguments_preserve_parent_and_unrelated_solver_bytes(
    argument_ancestor: Path, shell_edits: bool
) -> None:
    before = tree_hashes(argument_ancestor)
    original = argument_ancestor / "config/submission"
    result = build_tool_argument_fork(
        argument_ancestor, argument_ancestor.parent / "arguments", "test", shell_edits=shell_edits
    )
    assert tree_hashes(argument_ancestor) == before
    changed = tree_hashes(result)
    assert {p for p, digest in tree_hashes(original).items() if changed[p] != digest} == (
        {"prompts/system.md", "agent.yaml"} if shell_edits else {"prompts/system.md"}
    )
    original_yaml = yaml.compose((original / "agent.yaml").read_text())
    result_yaml = yaml.compose((result / "agent.yaml").read_text())
    assert isinstance(original_yaml, yaml.MappingNode)
    assert isinstance(result_yaml, yaml.MappingNode)
    original_tools = {k.value: v for k, v in original_yaml.value}["tools"]
    result_tools = {k.value: v for k, v in result_yaml.value}["tools"]
    assert [t.value for t in result_tools.value] == [
        t.value
        for t in original_tools.value
        if not shell_edits or t.value not in {"edit_file", "write_file"}
    ]
    prompt = (result / "prompts/system.md").read_text()
    assert prompt.startswith(TOOL_ARGUMENTS)
    if shell_edits:
        assert SHELL_EDITS in prompt
        assert BASELINE_EDIT not in prompt
        assert BASELINE_SHELL_EDIT in prompt
    else:
        assert prompt.endswith((original / "prompts/system.md").read_text())
    metadata = json.loads((result.parent / "candidate_source.json").read_text())
    assert metadata["candidate_sha256"] == tree_digest(result)
    assert metadata["source_references"][0]["experiment"] == argument_ancestor.name


@pytest.mark.parametrize("defect", ["stage", "budget", "missing_tool", "other_family"])
def test_tool_argument_fork_rejects_incompatible_sources(
    argument_ancestor: Path, defect: str
) -> None:
    source = argument_ancestor / "config/submission"
    plan = json.loads((argument_ancestor / "run.json").read_text())
    if defect == "stage":
        with (source / "agent.yaml").open("a") as stream:
            stream.write("sub_agents: [repair]\n")
    elif defect == "budget":
        (source / "eval_config.yaml").write_text("evaluation: {}\n")
    elif defect == "missing_tool":
        path = source / "agent.yaml"
        path.write_text(path.read_text().replace("  - read_file\n", ""))
    else:
        plan["method"] = "alpha-agent"
    plan["candidate_sha256"] = tree_digest(source)
    (argument_ancestor / "run.json").write_text(json.dumps(plan))
    destination = argument_ancestor.parent / "invalid-arguments"
    with pytest.raises(ValueError, match="root six-minute baseline"):
        build_tool_argument_fork(argument_ancestor, destination, "invalid")
    assert not destination.exists()


@pytest.fixture
def shell_ancestor(argument_ancestor: Path) -> Path:
    submission = build_tool_argument_fork(
        argument_ancestor, argument_ancestor.parent / "shell/config", "shell", shell_edits=True
    )
    run = submission.parent.parent
    metadata = json.loads((submission.parent / "candidate_source.json").read_text())
    (run / "run.json").write_text(
        json.dumps(
            {
                "eval_protocol": "external_dev",
                "method": "baseline",
                "variant": "shell",
                "candidate_sha256": metadata["candidate_sha256"],
            }
        )
    )
    (run / "metrics.json").write_text(json.dumps({"status": "done", "incomplete": False}))
    return run


def test_literal_fork_changes_only_guidance_and_preserves_completed_source(
    shell_ancestor: Path,
) -> None:
    before = tree_hashes(shell_ancestor)
    original = shell_ancestor / "config/submission"
    result = build_literal_edit_fork(
        shell_ancestor, shell_ancestor.parent / "literals", "literal-edits360"
    )
    assert tree_hashes(shell_ancestor) == before
    changed = tree_hashes(result)
    assert {p for p, digest in tree_hashes(original).items() if changed[p] != digest} == {
        "prompts/system.md"
    }
    assert (result / "prompts/system.md").read_text() == (
        LITERAL_EDITS + "\n" + (original / "prompts/system.md").read_text()
    )
    metadata = json.loads((result.parent / "candidate_source.json").read_text())
    assert metadata["source_references"][0]["experiment"] == shell_ancestor.name
    assert metadata["candidate_sha256"] == tree_digest(result)


@pytest.mark.parametrize("defect", ["edit_tool", "missing_read", "guide", "stage", "budget"])
def test_literal_fork_rejects_incompatible_sources(shell_ancestor: Path, defect: str) -> None:
    source = shell_ancestor / "config/submission"
    if defect in {"edit_tool", "missing_read", "stage"}:
        path = source / "agent.yaml"
        text = path.read_text()
        text = (
            text + "sub_agents: [repair]\n"
            if defect == "stage"
            else text.replace("  - read_file\n", "")
            if defect == "missing_read"
            else text + "  - edit_file\n"
        )
        path.write_text(text)
    elif defect == "guide":
        path = source / "prompts/system.md"
        path.write_text(path.read_text().replace(SHELL_EDITS, ""))
    else:
        (source / "eval_config.yaml").write_text("evaluation: {}\n")
    plan = json.loads((shell_ancestor / "run.json").read_text())
    plan["candidate_sha256"] = tree_digest(source)
    (shell_ancestor / "run.json").write_text(json.dumps(plan))
    destination = shell_ancestor.parent / "invalid-literals"
    with pytest.raises(ValueError, match="unchanged six-minute shell baseline"):
        build_literal_edit_fork(shell_ancestor, destination, "invalid")
    assert not destination.exists()
