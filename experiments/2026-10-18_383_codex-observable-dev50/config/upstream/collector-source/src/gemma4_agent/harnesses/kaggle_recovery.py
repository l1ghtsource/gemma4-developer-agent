import hashlib
import json
import shutil
from pathlib import Path

import yaml

from gemma4_agent.harnesses.candidates import BASIC_TOOLS, agent
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS, METHODS
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

PARENT_NUMBERS = dict(zip(METHODS, range(40, 48), strict=True))
STRATEGIES = {
    "mini-swe-agent": "Use a thin action loop: one short shell command or function call at a time. Identify the cause from source and the issue, apply a minimal fix, then run one small reproducer. A reproducer is optional when the defect is clear; do not spend the entire session building it.",
    "live-swe-agent": "Use an adaptive shell loop. If two commands fail for the same reason, change the approach. Create a small task-specific helper only when it replaces several repeated searches or checks; keep temporary helpers under /tmp and run them with run_command. Stop exploring when the source shows a plausible cause and apply the fix before refining the helper.",
    "swe-agent": "Use bounded navigation and exact block editing. Locate a symbol with search, read a 60-line window, then edit. After an old_string mismatch use repair-helper replace or re-read the indicated block; do not repeat the same failed edit. Review the changed source and cover the nearest caller or boundary condition.",
    "agentless": "Use the query plan from the first stage to localize the implementation. Perform file and function localization together, then repair and validate in this same stage. Prefer the smallest coherent patch; there are no additional localization or validation agents waiting after you.",
    "openhands": "Use a compact CodeAct cycle: state one causal hypothesis, execute one action, inspect its observation and refine the hypothesis only if contradicted. Apply the source fix before building an elaborate reproducer. Repeated setup or fixture failures are a reason to use an inline check, not to rewrite the test environment.",
    "opencode": "Read the nearby implementation conventions and the most relevant existing test before editing. Repair the reported behavior, including exact public API names and edge cases. Verify once, inspect the diff once and submit; do not investigate file-count differences caused by harness scaffolding.",
    "qwen-code": "Use a short plan of at most three steps: locate, implement, verify. Choose function names and argument names only from the supplied schemas. Use run_command for literal grep or git grep and read_file for source; native planning, search, permission and subagent tools do not exist here. Reuse earlier observations instead of repeating searches after a summary.",
}
POLICY = """
You are an autonomous repository repair agent. Solve the issue using the provided source and tools.
{strategy}

Execution contract:
- Only registered function calls execute tools. Text code blocks are explanations. Use the argument names in the actual schemas, including filepath, old_string and new_string when offered.
- Shell commands start at the repository root in fresh subshells. Use relative repository paths. No network, package installation or interactive questions are available.
- Search specific identifiers or error strings first. Read at most 60 lines around a hit. Record one short NOTE with the file, causal hypothesis and planned edit so it survives context summarization. Avoid re-reading unchanged source.
- The repair-helper skill provides bounded search/view, safe exact replacement with fuzzy location suggestions, and syntax/diff review. Call run_skill_script with skill_name="repair-helper", file_path="scripts/tools.py", args=["search", "identifier", "error text"], ["view", "path.py", "10", "60"], ["replace", "path.py", "exact old block", "new block"], or ["review"]. A failed replace does not mutate the file; read its suggested lines once and retry exactly.
- Move to an applied implementation fix after a few useful observations. Aim for source edits by the sixth useful action when evidence permits. Do not fabricate a change when the cause is still uncertain; narrow the unresolved question instead. Preserve exact exception messages, signatures and documented behavior.
- Read existing tests as evidence, but leave their contents unchanged. Do not create repository test files or modify dependencies/test configuration. Root conftest.py and pytest.ini may already be harness scaffolding: never remove, edit, unstage or restore them because their file count looks surprising.
- Run a targeted test or small inline reproducer after editing. Use run_command for /tmp scratch files; write_file only accepts repository paths. Bound an exploratory test with timeout 30s, redirect output to /tmp/repair-test.log, print its last 40 lines and preserve its exit code. Never run bare pytest or a full-repository sweep. Missing fixtures/packages are not proof that the source fix is wrong; use an available narrow check and report what could not be verified.
- Remove only scratch files you created inside the repository. Check the diff for unintended test/config edits. After a successful submit_patch, reply with one sentence and no further tools. Do not repeatedly submit to adjust harness file counts.
- The whole session has 270 virtual L4 seconds, 45 counted tools and 80 model turns; the command cap remains 300 seconds. These are experimental budgets. Use get_status if needed to check remaining time. Reserve time for one verification and submission; avoid long reasoning or repeated exploration once a plausible fix is ready.

Issue:
{{problem_description}}

Hints:
{{hints?}}
"""
SKILL = """---
name: repair-helper
description: Bounded lexical search, source windows, exact edits and syntax review
---

Use run_skill_script with skill_name repair-helper and file_path scripts/tools.py.
Arguments: [search, identifier, error text], [view, relative/path.py, 10, 60],
[replace, relative/path.py, exact old block, new block], or [review].
Search is literal and returns ranked source/test paths. View caps at 60 numbered lines.
Replace applies only a unique exact match and rejects Python syntax errors. Fuzzy
candidate lines are suggestions, never automatic edits. Review includes staged and
unstaged changes, checks Python syntax and whitespace, and does not execute tests.
"""


def build_recovery(root: Path, method: str, output: Path) -> Path:
    """Freeze one evidence-driven descendant per method and an unchanged baseline control."""
    parents = list((root / "experiments").glob(f"*_{PARENT_NUMBERS[method]:03d}_*"))
    if len(parents) != 1:
        raise ValueError("Missing completed comparison parent")
    parent = parents[0]
    if json.loads((parent / "metrics.json").read_text())["status"] != "done":
        raise ValueError("Parent comparison is incomplete")
    plan = json.loads((parent / "run.json").read_text())
    source = parent / "config/submission"
    if tree_digest(source) != plan["candidate_sha256"]:
        raise ValueError("Parent solver changed")
    submission = output / "submission"
    shutil.copytree(source, submission)
    metadata = json.loads((parent / "config/candidate_source.json").read_text())
    stage_sampling = {}
    if method != "baseline":
        shutil.rmtree(submission / "prompts")
        (submission / "prompts").mkdir()
        for folder in ("skills", "sub_agents"):
            if (submission / folder).exists():
                shutil.rmtree(submission / folder)
        skill = submission / "skills/repair-helper"
        (skill / "scripts").mkdir(parents=True)
        (skill / "SKILL.md").write_text(SKILL)
        assets = Path(__file__).parent / "assets"
        (skill / "scripts/tools.py").write_text(
            (assets / "workspace_root.py").read_text()
            + "\n"
            + (assets / "repair_helper.py").read_text()
            + '\nif __name__ == "__main__":\n    main(_workspace_root())\n'
        )
        sampling = yaml.safe_load((submission / "configs/sampling.yaml").read_text())
        sampling.update(
            max_output_tokens=4096,
            thinking_config={"include_thoughts": True, "thinking_budget": 1024},
        )
        (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
        (submission / "prompts/system.md").write_text(POLICY.format(strategy=STRATEGIES[method]))
        role = agent(
            method.replace("-", "_") + "_recovery",
            "prompts/system.md",
            BASIC_TOOLS,
            skills=["skills/repair-helper"],
        )
        if method == "agentless":
            (submission / "sub_agents").mkdir()
            planner = dict(sampling) | {
                "max_output_tokens": 512,
                "thinking_config": {"include_thoughts": True, "thinking_budget": 128},
            }
            stage_sampling = {"query_plan": planner, "repair": sampling}
            (submission / "configs/localize.yaml").write_text(
                yaml.safe_dump(planner, sort_keys=False)
            )
            (submission / "prompts/localize.md").write_text(
                "Extract only the issue's explicit paths, symbols, error strings and acceptance criteria into a concise search plan (at most 120 words). You have no tools and must finish with this report in one response. Do not guess repository contents or a fix.\nIssue:\n{problem_description}\n"
            )
            (submission / "sub_agents/localize.yaml").write_text(
                agent(
                    "agentless_query_plan",
                    "prompts/localize.md",
                    [],
                    output_key="query_plan",
                    include_prefix="../",
                ).replace("configs/sampling.yaml", "configs/localize.yaml")
                + "include_contents: none\n"
            )
            (submission / "prompts/system.md").write_text(
                (submission / "prompts/system.md").read_text()
                + "\nIssue query plan:\n{query_plan?}\n"
            )
            (submission / "sub_agents/repair.yaml").write_text(
                role.replace("!include ", "!include ../") + "include_contents: none\n"
            )
            (submission / "agent.yaml").write_text(
                yaml.safe_dump(
                    {
                        "agent_class": "SequentialAgent",
                        "name": "agentless_query_repair",
                        "sub_agents": [
                            {"config_path": "sub_agents/localize.yaml"},
                            {"config_path": "sub_agents/repair.yaml"},
                        ],
                    },
                    sort_keys=False,
                )
            )
        else:
            (submission / "agent.yaml").write_text(role)
        changes = "Bundled compact method-specific recovery policy, bounded lexical/exact-edit skill, 1024 thinking / 4096 output allowance; Agentless uses a tool-free query planner followed by one repair/validation agent"
        metadata["compatibility_limitations"] = [
            "Optimized ADK descendant with rewritten instructions and replacement skill tools; no upstream native-equivalence claim",
            "Official ADK history/compaction and retry behavior retained; original native schedulers and context processors are not reproduced",
            "Bundled policy, tools and generation changes cannot establish individual component gains",
            "H200 inference and virtual TP4 L4 fit do not certify physical L4 throughput or memory",
        ]
    else:
        sampling = metadata["sampling"]
        changes = "Unchanged pinned sub1 solver package repeated as the common-protocol control"
    budgets = yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
    if budgets != EVALUATION_BUDGETS["andrey"]:
        raise ValueError("Recovery must retain the common evaluation budgets")
    metadata.update(
        parent_exp=parent.name,
        variant="recovery-v1" if method != "baseline" else "baseline-repeat",
        campaign="kaggle-external317-recovery-v1",
        hypothesis="Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget"
        if method != "baseline"
        else "Measure repeat variation of the unchanged sub1 control",
        single_change=changes,
        method_strategy=STRATEGIES.get(method),
        candidate_sha256=tree_digest(submission),
        solver_files_sha256=tree_hashes(submission),
        sampling=sampling,
        stage_sampling=stage_sampling,
        parent_candidate_sha256=plan["candidate_sha256"],
        failure_analysis_path=str(parent.relative_to(root) / "artifacts/failure_analysis.json"),
        failure_analysis_sha256=hashlib.sha256(
            (parent / "artifacts/failure_analysis.json").read_bytes()
        ).hexdigest(),
        reproduction_scope="Optimized Kaggle ADK descendant; original method is ancestry, not a native reproduction"
        if method != "baseline"
        else metadata["reproduction_scope"],
    )
    write_json(output / "candidate_source.json", metadata)
    return submission
