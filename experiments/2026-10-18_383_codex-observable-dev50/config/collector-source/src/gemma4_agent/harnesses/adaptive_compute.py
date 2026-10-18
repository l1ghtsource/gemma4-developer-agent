import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.alpha_candidates import BASELINE_IMPORT_CHECK, completed_source
from gemma4_agent.harnesses.candidates import BASIC_TOOLS, MODEL
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

EXPERT_PROFILES = {"medium": (4096, 2048), "deep": (8192, 4096)}
ROOT_POLICY = """Resolve the repository issue supplied in the user message. Use source evidence
and registered function calls in /workspace, an offline repository sandbox.
You have a shared 360-second, 40-tool, 60-turn session and 32768 context. The expert
consumes the same budget. Keep observations and visible notes short.

Locate the issue's literal identifiers with a narrow repository search. Read
the responsible function and its nearest relevant caller or existing test in
bounded windows. read_file takes filepath,start_line,end_line; specify both
bounds and read at most 60 lines. Batch related known-path reads in run_command.

Use source_expert once before implementation if the change affects a public
signature/default/type/exception contract or multiple implementation files,
or after a concrete edit/API observation blocks your current hypothesis.
First use get_status: it reports the shared remaining time, not a diff. With
less than 120 seconds left, skip delegation and complete the evidenced repair.
The request names observed paths/line ranges, exact outstanding requirements
and the blocking observation. The expert independently receives the full issue.
{delegation}
Do not delegate straightforward local changes without these triggers. Never
invoke the expert twice or use it to paraphrase the issue. These are workflow
instructions, not separate enforced stage caps.

Apply the smallest coherent source repair once the causal branch is visible.
Cover required callers, exports and option declarations/consumers. Preserve
literal names, return types, defaults, exception classes/text and neighboring
behavior. Do not make a guessed edit simply because exploration took time.
edit_file takes filepath, old_string, new_string: copy a short exact block with
actual newlines. After a mismatch, reread that window and correct the payload.
For shell editing, quote the heredoc, assert one exact match and ast.parse before
writing Python. A broad file rewrite is unnecessary for a local change.

Keep tests,dependency/build configuration and initial conftest.py/pytest.ini
scaffold unchanged. Scratch belongs in /tmp. Do not install dependencies,build
mock environments or copy the issue's whole reproducer into the repository.
After the complete source repair, run one import check with timeout 20s. If an unchanged
dependency prevents import, use one py_compile check of the changed files.
Correct a source error revealed by that check once; do not repeatedly repair setup.
The import check does not prove behavior. Preserve a justified repair when setup
is unavailable. Inspect a short source diff with run_command when needed.
Call submit_patch once, then end. The current SDK reports modified_files: a nonempty
source submission is final. An empty submission permits one evidenced correction
and resubmission; do not loop over scaffold files or repeatedly submit.
"""
DELEGATION = {
    "analyze": "The expert returns a source-grounded plan and concrete contract risks. You retain responsibility for every edit,verification and submission. Implement only proposals supported by visible source;uncertainty alone does not justify a rewrite.",
    "repair": "The expert can apply the source fix in this same workspace and returns its changed paths or a concrete blocker. Inspect that result,preserve its evidenced changes and complete any remaining correction/import/submission yourself. Do not independently redo a completed repair.",
}
EXPERT_POLICY = """You are source_expert, a fresh-context Gemma expert called for a specific source
contract or blocked repair. The caller supplies observed paths and line ranges.
Use the actual definitions as evidence; the caller's hypothesis may be wrong.

Issue:
{problem_description}

Read the relevant source and, when needed, the nearest caller or existing test.
Use bounded read_file windows with filepath, start_line, end_line. Preserve exact
public names, signatures, defaults, return types, exception behavior and existing
branches outside the issue. If a setting is added, follow its declaration, loaded
default and consuming code. Do not invent hidden-test or upstream requirements.
{mode}
Return at most 150 words with changed/proposed paths, a specific causal explanation
and any unresolved observation. Start with PLAN,APPLIED or BLOCKED. No generic
checklist, long transcript, second expert or repeated search. Your tools/model calls
consume the caller's remaining session budget. get_status reports this shared
budget. If it is nearly exhausted, return the best evidenced result immediately.
"""
EXPERT_MODES = {
    "analyze": "You have read_file and get_status only. Use at most three small source/test windows. Return the smallest concrete repair plan,including an affected caller/default boundary when applicable. You cannot edit,execute or submit;do not claim a passing behavior check.",
    "repair": "Use at most eight useful actions to apply one coherent source repair. run_command,read_file,edit_file,write_file and get_status are available;submit_patch is not. Use exact observed edits and parse Python before shell writes. Never modify tests/configuration or initialize helpers. After applying the fix,return APPLIED and end;the caller performs its import check and submission. For insufficient evidence,return BLOCKED instead of guessing. Action bounds are guidance,not a separate budget.",
}


def generation(output: int, thinking: int) -> dict[str, Any]:
    """Specify independent generation envelopes within one shared session."""
    return {
        "temperature": 0.2,
        "top_p": 0.95,
        "max_output_tokens": output,
        "thinking_config": {"include_thoughts": True, "thinking_budget": thinking},
    }


def build_adaptive_compute_fork(
    source_run: Path, output: Path, variant: str, *, mode: str, profile: str
) -> Path:
    """Compare complete thin-root/deep-expert systems without claiming component effects."""
    if mode not in EXPERT_MODES or profile not in EXPERT_PROFILES:
        raise ValueError("Unknown expert mode or generation profile")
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
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or not isinstance(instruction, yaml.ScalarNode)
        or instruction.tag != "!include"
        or instruction.value != "prompts/system.md"
        or (original / "sub_agents").exists()
        or (original / "prompts/system.md").read_text().count(BASELINE_IMPORT_CHECK) != 1
        or yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
        != EVALUATION_BUDGETS["six-minute"]
    ):
        raise ValueError("Adaptive compute requires a root six-minute import-only baseline")
    submission = output / "submission"
    shutil.copytree(original, submission)
    root_sampling = generation(4096, 1024)
    expert_sampling = generation(*EXPERT_PROFILES[profile])
    (submission / "prompts/system.md").write_text(ROOT_POLICY.format(delegation=DELEGATION[mode]))
    (submission / "prompts/expert.md").write_text(
        EXPERT_POLICY.replace("{mode}", EXPERT_MODES[mode])
    )
    for name, values in [("sampling", root_sampling), ("expert", expert_sampling)]:
        (submission / f"configs/{name}.yaml").write_text(yaml.safe_dump(values, sort_keys=False))
    root_yaml = yaml.safe_dump({"name": "alpha_adaptive", "model": MODEL}, sort_keys=False)
    root_yaml += "instruction: !include prompts/system.md\n"
    root_yaml += yaml.safe_dump(
        {
            "tools": [
                *BASIC_TOOLS,
                {
                    "agent_tool": {
                        "config_path": "sub_agents/expert.yaml",
                        "skip_summarization": True,
                    }
                },
            ]
        },
        sort_keys=False,
    )
    root_yaml += "generate_content_config: !include configs/sampling.yaml\n"
    (submission / "agent.yaml").write_text(root_yaml)
    stages = submission / "sub_agents"
    stages.mkdir()
    tools = ["read_file", "get_status"] if mode == "analyze" else BASIC_TOOLS[:-1]
    expert = yaml.safe_dump(
        {
            "name": "source_expert",
            "model": MODEL,
            "description": "Resolve a concrete source contract or blocked implementation.",
            "include_contents": "none",
            "tools": tools,
        },
        sort_keys=False,
    )
    expert += "instruction: !include ../prompts/expert.md\ngenerate_content_config: !include ../configs/expert.yaml\n"
    (stages / "expert.yaml").write_text(expert)
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="adaptive-compute360-v1",
        source_references=[ancestry],
        hypothesis="A lower-cost thin repair loop with conditional fresh-context contract analysis or delegated source repair may preserve difficult reasoning while reducing routine generation cost",
        single_change="Complete system candidate: concise root policy,stock six tools,4096/1024 root generation and one conditional fresh-context expert with declared tools/generation;shared caps,import verification and official compactor unchanged.No isolated component attribution",
        sampling=root_sampling,
        stage_sampling={"source_expert": expert_sampling},
        expert_mode=mode,
        expert_profile=profile,
        compatibility_requirements={"adaptive_expert": mode},
        compatibility_limitations=[
            "Delegation trigger,one-expert rule and action bounds are prompt guidance",
            "Analyze role is read-only;repair role changes the same workspace and cannot submit",
            "Expert and compaction costs share the task budget;H200 is not L4 qualification",
        ],
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission
