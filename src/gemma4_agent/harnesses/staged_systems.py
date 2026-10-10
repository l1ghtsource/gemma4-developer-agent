import json
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.adaptive_compute import (
    EXPERT_MODES,
    EXPERT_POLICY,
    build_adaptive_compute_fork,
    generation,
)
from gemma4_agent.harnesses.candidates import BASIC_TOOLS, MODEL
from gemma4_agent.harnesses.patch_review import (
    REVIEW_PROMPT,
    REVIEW_SAMPLING,
    build_patch_review_fork,
)
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

REPAIR_POLICY = """Implement the repository issue in /workspace. This is an offline sandbox.
All stages share 360 seconds, 40 tools, 60 turns and 32768 context. Keep source
observations bounded and do not spend the budget repairing the environment.

Issue:
{problem_description}

Locate literal issue identifiers with a narrow git grep using run_command.
Read the responsible function and a relevant caller or existing test. read_file
takes filepath, start_line, end_line; specify both bounds and at most 60 lines.
Make the smallest coherent source repair once its causal branch is visible.
Preserve exact API names, defaults, return types, exception classes/text and
neighboring behavior. Follow new options through declaration, loaded default
and consuming code. Include required callers and exports.
edit_file takes filepath, old_string, new_string with actual source newlines.
After a mismatch, reread that small window and correct the payload once.
Shell editing uses a quoted Python heredoc, one exact match and ast.parse before
writing. Do not broadly rewrite files or make a guessed edit to satisfy a turn count.
Do not change tests, dependencies, build configuration or existing test scaffold.
Put scratch in /tmp. Do not install packages or construct mock environments.
{conclusion}
"""
REPAIR_REPORT = """A separate review and finalization stage follows automatically. You cannot
submit. After the source repair, return PATCH_READY with changed file paths,
small line ranges, the causal change and any specific unresolved requirement.
If blocked, return BLOCKED with the actual observation and locations found.
Do not run tests or build a reproducer. End with this concise report; do not
try unavailable submission functions or delegate another agent."""
FINAL_POLICY = """You own final correction and submission for this shared six-minute session.

Issue:
{problem_description}

Prior source work:
{source_report?}

{review}
An absent report supplies no evidence of completed work or a successful review.
Inspect the actual source or short git diff to understand prior changes; do
not blindly trust the report. Keep an evidenced complete patch. If a report
identifies a concrete issue contradiction, verify that source site and correct
only the contradiction. Uncertainty alone does not justify rewriting a fix.
If prior work is blocked or incomplete, implement the smallest source-grounded
completion. Preserve exact callers, defaults, names, types and error contracts.
Use bounded read_file windows and short exact edit_file replacements. Do not
modify tests, dependency/build settings or pre-existing scaffold.
Run one import check with timeout 20s. If an unchanged dependency prevents it,
use py_compile on the changed Python files once. A passing import is not a
behavioral proof. Correct a revealed source defect once; do not repair setup.
Call submit_patch and end immediately when status is ok and patch_size is
positive. The actual SDK returns patch_size and files_changed. A zero patch
allows one evidenced source correction and resubmission; do not loop over
scaffold files. All stages, compaction and tools consume the same budget.
"""


def stage(
    submission: Path,
    name: str,
    prompt: str,
    tools: list[str],
    sampling: dict[str, Any],
    *,
    output_key: str | None = None,
) -> None:
    """Write one fresh-context stage with an explicit shared-state report contract."""
    values: dict[str, Any] = {
        "name": name,
        "model": MODEL,
        "include_contents": "none",
        "tools": tools,
    }
    if output_key:
        values["output_key"] = output_key
    (submission / f"prompts/{name}.md").write_text(prompt)
    (submission / f"configs/{name}.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    text = yaml.safe_dump(values, sort_keys=False)
    text += f"instruction: !include ../prompts/{name}.md\n"
    text += f"generate_content_config: !include ../configs/{name}.yaml\n"
    (submission / f"sub_agents/{name}.yaml").write_text(text)


def build_staged_system(
    source_run: Path,
    output: Path,
    variant: str,
    *,
    family: str,
    mode: str,
    profile: str = "medium",
) -> Path:
    """Replace ignored optional AgentTools with mechanically sequenced source work."""
    if family not in {"review", "expert"}:
        raise ValueError("Unknown staged system family")
    if family == "review":
        submission = build_patch_review_fork(source_run, output, variant, mode=mode)
    else:
        submission = build_adaptive_compute_fork(
            source_run, output, variant, mode=mode, profile=profile
        )
    metadata = json.loads((output / "candidate_source.json").read_text())
    # This builder has not returned/frozen its output yet; discard intermediate role files.
    for path in (submission / "sub_agents").glob("*.yaml"):
        path.unlink()
    if family == "review":
        stage(
            submission,
            "implement",
            REPAIR_POLICY.replace("{conclusion}", REPAIR_REPORT),
            BASIC_TOOLS[:-1],
            metadata["sampling"],
            output_key="source_report",
        )
        trigger = (
            "Inspect every applied source patch when budget permits."
            if mode == "required"
            else "Inspect source when the patch affects a public signature/default/type/exception contract or multiple implementation files, or a concrete caller remains uncertain. Otherwise return SKIP without an investigation."
        )
        review = (
            REVIEW_PROMPT
            + "\nPrior implementation report:\n{source_report?}\n"
            + "If that report is absent, return UNVERIFIED without inventing source locations.\n"
            + trigger
        )
        stage(
            submission,
            "review_patch",
            review,
            ["get_status", "read_file"],
            REVIEW_SAMPLING,
            output_key="patch_review_report",
        )
        final = FINAL_POLICY.replace(
            "{review}",
            "Independent review:\n{patch_review_report?}\nCorrect only a concrete source-grounded DEFECT. NO_OBSERVED_DEFECT, UNVERIFIED and SKIP do not justify rewriting.",
        )
        stage(submission, "finalize", final, BASIC_TOOLS, generation(4096, 1024))
        names = ["implement", "review_patch", "finalize"]
        roles = {"review_patch": REVIEW_SAMPLING, "finalize": generation(4096, 1024)}
    else:
        policy = EXPERT_POLICY.replace("{mode}", EXPERT_MODES[mode])
        policy = policy.replace(
            "The caller supplies observed paths and line ranges.",
            "You are the first source-work stage; locate literal identifiers with narrow git grep through run_command.",
        ).replace("The caller's hypothesis may be wrong.", "Use actual source as evidence.")
        policy = policy.replace("the caller's", "the shared").replace(
            "the caller performs", "the final stage performs"
        )
        policy = policy.replace(
            "You have read_file and get_status only.",
            "Use run_command only for narrow source navigation, read_file for bounded observations and get_status for the shared budget.",
        )
        policy = policy.replace("You cannot edit,execute or submit", "Do not edit or submit")
        policy = policy.replace(
            "The caller supplies observed paths and line ranges.",
            "Locate issue identifiers with run_command before bounded reads.",
        )
        tools = (
            ["run_command", "read_file", "get_status"] if mode == "analyze" else BASIC_TOOLS[:-1]
        )
        expert_sampling = metadata["stage_sampling"]["source_expert"]
        stage(
            submission, "source_expert", policy, tools, expert_sampling, output_key="source_report"
        )
        stage(
            submission,
            "finalize",
            FINAL_POLICY.replace("{review}", ""),
            BASIC_TOOLS,
            metadata["sampling"],
        )
        names = ["source_expert", "finalize"]
        roles = {"source_expert": expert_sampling}
    (submission / "agent.yaml").write_text(
        yaml.safe_dump(
            {
                "agent_class": "SequentialAgent",
                "name": "alpha_" + family,
                "sub_agents": [{"config_path": f"sub_agents/{name}.yaml"} for name in names],
            },
            sort_keys=False,
        )
    )
    for path in (submission / "prompts").glob("*.md"):
        if path.stem not in names:
            path.unlink()
    for path in (submission / "configs").glob("*.yaml"):
        if path.stem not in names:
            path.unlink()
    first_prompt = submission / f"prompts/{names[0]}.md"
    text = first_prompt.read_text()
    issue = "Issue:\n{problem_description}\n\n"
    if text.count(issue) != 1:
        raise ValueError("First stage must declare exactly one removable issue block")
    first_prompt.write_text(
        text.replace(issue, "The full issue is supplied in the SDK user message.\n\n")
    )
    metadata.update(
        campaign="staged-alpha-systems360-v4",
        architecture="explicit SequentialAgent source-work stages with fresh contexts and output_key handoff",
        hypothesis="Mechanically realize independent source review or deep source work and tolerate an empty role response without a missing-report abort; actual source work and report delivery remain required compatibility evidence",
        single_change="Bundled staged system with one complete issue per stage: initial SDK user message, later fresh-context system instructions. Optional report-state placeholders tolerate an empty role response without claiming source work or review occurred. Preserves global budgets and official compactor. No isolated component attribution or optional-delegation equivalence",
        report_handoff="ADK optional state syntax tolerates missing source/review reports; required issue delivery and actual role/report compatibility gates remain intact. Final correction inspects actual source, not an invented report",
        stage_sampling=roles,
        compatibility_requirements={
            "staged_source_work": family,
            "mode": mode,
            "single_stage_issue": True,
        },
        compatibility_limitations=[
            "Stage sequence, fresh contexts, declared schemas and state delivery are enforced by ADK; action bounds and conditional-review decisions are guidance",
            "Analysis has a shell tool for navigation; avoiding mutation is guidance, unlike the reviewer's enforced read-only schemas",
            "All stages consume one shared budget; H200 timing is not L4 qualification",
        ],
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata)
    return submission
