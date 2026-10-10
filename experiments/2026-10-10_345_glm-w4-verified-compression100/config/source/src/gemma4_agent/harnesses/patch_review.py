import json
import shutil
from pathlib import Path

import yaml

from gemma4_agent.harnesses.alpha_candidates import BASELINE_IMPORT_CHECK, completed_source
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

REVIEW_SAMPLING = {
    "temperature": 0.2,
    "top_p": 0.95,
    "max_output_tokens": 2048,
    "thinking_config": {"include_thoughts": True, "thinking_budget": 512},
}
REVIEW_PROMPT = """Review an already applied source patch against the issue below. You have a
fresh context and read-only tools. The caller's explanation is a hypothesis,
not proof that the patch is correct. Do not implement or submit anything.

Issue:
{problem_description}

The request names the changed paths and line ranges. Read the actual changed
source and, when needed, one visible caller or existing test: at most two small
windows with read_file, explicitly specifying
filepath, start_line and end_line. Do not search broadly or request commands.
Check the issue's literal requirements against the changed branch and its
visible caller: public names, defaults, return types, exception class/text and
neighboring behavior. A successful import does not establish these properties.
Do not invent requirements, hidden tests or an expected upstream patch.

Return at most 120 words. Start with DEFECT, NO_OBSERVED_DEFECT or UNVERIFIED.
For each concrete defect, name the observed path/line and input or caller that
demonstrates the mismatch, followed by the smallest required correction.
get_status reports shared budget and submission state; it does not return a diff.
Distinguish a visible contradiction from uncertainty. If evidence is insufficient,
say UNVERIFIED and identify the missing observation; do not prescribe a rewrite.
No generic checklist, reproducer, implementation code or second review round.
"""
REVIEW_COMMON = """

## Independent patch review
The review_patch function invokes another Gemma agent with a fresh context and
read-only source access. Its model calls and tools consume this same six-minute,
40-tool session budget; it is not free. Keep time for correction and submission.
{trigger}
Call review_patch at most once, after applying a coherent source patch and before
submission. Its request names the changed files, observed line ranges and remaining
uncertainty; the reviewer receives the full issue independently and inspects the
actual source. Do not include a long transcript or ask it to implement.
Use get_status first when needed: if less than 60 seconds remain, skip the review
and preserve the evidenced patch. This threshold is guidance, not a separate cap.
For a concrete DEFECT grounded in visible source, inspect that site and correct
only that contradiction, then use the existing import/compile route and submit.
For NO_OBSERVED_DEFECT or UNVERIFIED, preserve the patch and submit; do not build
mock fixtures or start another investigation. The review is source analysis,
not execution verification. A passing import or review never proves hidden tests.
After a successful submit_patch, end immediately. Do not call the reviewer again.
"""
REVIEW_TRIGGERS = {
    "required": "Request one review for every applied source patch when the remaining budget permits it. This review precedes section 4's immediate submission.",
    "conditional": "Request review only when the applied patch changes a public signature, default, return type, exception behavior or more than one implementation file, or when a concrete caller/requirement remains uncertain. For a straightforward local change with no such uncertainty, follow immediate submission directly.",
}


def build_patch_review_fork(source_run: Path, output: Path, variant: str, *, mode: str) -> Path:
    """Add a read-only, fresh-context reviewer to a completed import-only baseline."""
    if mode not in REVIEW_TRIGGERS:
        raise ValueError("Unknown patch review mode")
    ancestry = completed_source(source_run)
    original = source_run / "config/submission"
    metadata = json.loads((original.parent / "candidate_source.json").read_text())
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    instruction = fields.get("instruction")
    tools = fields.get("tools")
    sampling = fields.get("generate_content_config")
    prompt = (original / "prompts/system.md").read_text()
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or "review_patch" in prompt
        or (original / "sub_agents").exists()
        or not isinstance(instruction, yaml.ScalarNode)
        or instruction.tag != "!include"
        or instruction.value != "prompts/system.md"
        or not isinstance(sampling, yaml.ScalarNode)
        or sampling.tag != "!include"
        or sampling.value != "configs/sampling.yaml"
        or not isinstance(tools, yaml.SequenceNode)
        or any(not isinstance(item, yaml.ScalarNode) for item in tools.value)
        or "submit_patch" not in [item.value for item in tools.value]
        or prompt.count(BASELINE_IMPORT_CHECK) != 1
        or budgets != EVALUATION_BUDGETS["six-minute"]
    ):
        raise ValueError("Patch review requires a root six-minute import-only baseline")
    submission = output / "submission"
    shutil.copytree(original, submission)
    root_text = (submission / "agent.yaml").read_text()
    insertion = tools.end_mark.index
    root_text = (
        root_text[:insertion]
        + "  - agent_tool:\n      config_path: sub_agents/review.yaml\n"
        + "      skip_summarization: true\n"
        + root_text[insertion:]
    )
    (submission / "agent.yaml").write_text(root_text)
    (submission / "prompts/system.md").write_text(
        prompt + REVIEW_COMMON.format(trigger=REVIEW_TRIGGERS[mode])
    )
    (submission / "prompts/review.md").write_text(REVIEW_PROMPT)
    (submission / "configs/review.yaml").write_text(
        yaml.safe_dump(REVIEW_SAMPLING, sort_keys=False)
    )
    stages = submission / "sub_agents"
    stages.mkdir()
    (stages / "review.yaml").write_text(
        "name: review_patch\nmodel: gemma-4-31b-it-qat-w4a16-ct\n"
        "description: Review an applied source patch for concrete issue or API contradictions.\n"
        "instruction: !include ../prompts/review.md\n"
        "include_contents: none\ntools:\n  - get_status\n  - read_file\n"
        "generate_content_config: !include ../configs/review.yaml\n"
    )
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="patch-review360-v1",
        source_references=[ancestry],
        hypothesis="Fresh-context source review may catch incomplete API/default/error repairs without expensive reproducer setup; its cost and retained-case losses require matched measurement",
        single_change="Add one read-only Gemma AgentTool reviewer and its explicit invocation/correction policy; preserve root sampling, stock tools, import verification, official compactor and shared six-minute caps",
        review_mode=mode,
        compatibility_requirements={"independent_review": True},
        stage_sampling={"review_patch": REVIEW_SAMPLING},
        review_limitations=[
            "One-review and 60-second reserve instructions are not enforced callbacks",
            "Reviewer cannot execute behavior; no-observed-defect is not a passing test",
            "Nested model calls, tool calls and compaction require complete shared accounting",
        ],
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission
