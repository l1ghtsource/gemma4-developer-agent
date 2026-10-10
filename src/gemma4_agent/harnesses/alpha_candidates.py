import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.candidates import BASIC_TOOLS, agent
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

VARIANTS = ("import", "contract", "test", "adaptive", "fast", "deep")
POLICY = """Resolve the repository issue in the user message by changing its implementation.
Work from observed source and the literal required behavior. Keep notes short and
take one useful executable action per response. You have at most 360 seconds,
40 counted tools and 60 model turns; a command has a 60-second hard cap. These
are shared session budgets. Aim to complete ordinary repairs within 240 seconds;
use the remaining time only for an evidenced correction, not repeated exploration.

Locate the explicit issue identifiers with a bounded literal search. Inspect the
responsible function and the relevant caller, sibling or existing test together.
Do not read whole large files. Apply a coherent fix as soon as its cause is known,
usually within 6-10 useful actions. More searches require a concrete missing fact.
{contract}
Preserve exact public names, signatures, return types, defaults and error messages.
Follow a new option through its declaration, default and consuming code. Connect
a new helper to every required call site; defining it alone does not fix behavior.
Preserve neighboring input behavior and caller expectations. Use the existing
implementation's conventions instead of guessing an API from memory.

Call only the supplied functions. read_file uses filepath containing ONLY a
repository path, with start_line and end_line as separate integer arguments;
read at most 60 lines. edit_file uses three separate strings: filepath,
old_string, new_string. Copy a short exact old block from a fresh observation.
Use actual newlines and original indentation, without extra quote characters.
After a malformed call or unmatched edit, correct it once. If it fails again,
switch to run_command with a short quoted Python heredoc, assert a unique old
block, replace it, and ast.parse the candidate before writing. Never repeat
an identical failing payload or rewrite an entire file for a small change.

run_command starts a fresh subshell at repository root. Keep paths relative.
write_file accepts repository paths; scratch belongs in /tmp and must be created
through run_command. Leave tests, dependencies and configuration unchanged.
The pre-existing conftest.py and pytest.ini are harness scaffold: preserve them.
{verification}
A test timeout or an untouched dependency/fixture failure does not invalidate an
evidenced source fix. Stop that setup path; do not install dependencies or build
elaborate mocks. Change or revert the repair only after a concrete behavior result
demonstrates a source regression. If two observations contradict your hypothesis,
revise that hypothesis instead of repeating the same action.

Check get_status once after the first source repair, or earlier if budget is
unclear. With less than 60 seconds remaining, preserve the best coherent diff,
perform only a cheap syntax/import check if possible, and submit. Inspect the
source diff once. Call submit_patch once; after status=ok return Submitted and
end immediately. Do not clean scaffold files or call any further tools.
"""
CONTRACT = """Before the first edit, state one short CONTRACT/SITES note: the required
observable result and affected implementation, caller/export/default sites.
Include the next tool action in that same response; do not add a planning stage.
"""
IMPORT = """Verification: run one timeout 20s import of the changed public module/symbol.
Do not run tests, reproducers or inline assertions. If an untouched dependency
blocks import, use one py_compile command for changed Python files, then finish.
"""
TEST = """Verification: use one existing relevant test node/file with timeout 20s.
If it exposes an actual source regression, correct it once and rerun that check.
Capture the command exit code before printing a short log tail, and exit with
that same code. A successful tail command does not mean that the test passed.
Do not create a new reproducer or repair fixture/collection setup.
"""
ADAPTIVE = """Verification: choose one cheap check that covers the changed behavior.
For a straightforward local branch, use an available direct public call with an
assertion of the literal required output and one neighboring/default case.
For a caller/signature/default change, prefer the nearest existing relevant test.
Execute generated code when that is the changed behavior. Do not build a complex
fixture. Bound the single check with timeout 20s. Capture its exit code before
printing a short log tail and exit with that code. If it exposes an actual source
regression, correct it once and rerun the same check. If behavior cannot be checked
with the available environment, import the changed module once and finish.
"""
BOUNDARIES = """For changed options or flags, trace each independent decision to its consuming
branch. Add a tiny behavior map to the existing CONTRACT/SITES note: omitted
input, each option alone, and the interaction required by the issue. Preserve
stated override priority; do not accidentally nest independent decisions.
For a changed return/coercion contract, inspect every default and early-return
path in the responsible implementation, including fallback constants. Reuse
the repository's canonical public types; do not introduce same-named substitutes.
Preserve exception and warning classes as well as messages, following existing
public tests and sibling code. Before the single verification route, confirm
the required branches and connected call sites are present in the source diff.
Keep this review short and in the current action loop; add no planning stage.
"""
PAYLOAD_BLOCK = "\nIssue:\n{problem_description}\n\nHints:\n{hints?}"
FILTERED_FINISH = """Submission contract: submit_patch captures the implementation diff after the
official filter removes protected tests and configuration. Its files_changed
count describes that filtered patch, not every entry in git status or git diff.
Scaffold and protected changes can therefore make the two counts differ; this
does not indicate a failed submission. Never edit tests or configuration to make
the counts agree. A response with status=ok and patch_size greater than zero
means the source patch was captured. Immediately return the text Submitted,
without another tool call, cleanup, git add or commit. If patch_size is zero,
no implementation patch was captured: inspect and correct the source once if
budget remains; an identical resubmission cannot change the captured patch.
"""
ORIGINAL_FINISH = """source diff once. Call submit_patch once; after status=ok return Submitted and
end immediately. Do not clean scaffold files or call any further tools."""
CONDITIONAL_FINISH = """source diff once. Call submit_patch once for that diff and follow the submission
contract above. Do not clean scaffold files."""
TOOL_ARGUMENTS = """Tool arguments are separate JSON fields, not text appended to a path or value.
For read_file use {"filepath":"path.py","start_line":10,"end_line":40};
filepath contains only the repository path. run_command has one field, command,
containing the shell command. Put multiline Python in a quoted heredoc:
python3 - <<'PY'
... observed-source replacement code ...
PY
The shell must receive real newlines. Keep code backslashes inside that quoted
heredoc; do not run global escape replacements or unquoted command substitution.
For Python changes, assert that the exact old block occurs once and ast.parse
the complete candidate before writing it. A rejected syntax check leaves the
previous source intact. For other formats, use their parser where available.
"""
EDIT_ARGUMENTS = """edit_file requires exactly three separate string fields: filepath, old_string,
new_string. write_file requires filepath and content. Never put old_string's key
inside new_string, double-escape a code block, or omit the target filepath.
After one malformed edit/write call, use run_command and a quoted Python heredoc
for that source change. Do not retry the malformed multi-field payload repeatedly.
"""
SHELL_EDITS = """Use run_command for source edits and new files; edit_file and write_file are
not available. Keep read_file for bounded source observations. A short exact
replacement is sufficient; preserve unrelated source and the existing scaffold.
"""
LITERAL_EDITS = """Source-edit literal safety: choose Python string delimiters that do not occur
inside the observed source block. A triple-double-quoted docstring cannot go
inside a triple-double-quoted replacement string. Prefer raw triple-single-quoted
strings for those blocks only when they contain no triple-single-quote sequence;
otherwise use escaped ordinary string literals. Preserve code backslashes and
real line breaks, including original indentation.
For EVERY replacement, assert that its exact old block occurs once in the current
candidate before replacing it. A zero-match replacement is a failed edit, not
success. Prepare all changed files in memory and ast.parse each complete candidate
before writing any of them. Abort that command on a failed count or parse, keeping
the previous source intact. In the resulting diff, confirm that a newly added
helper is called from the required existing branch; a definition alone is unused.
Keep this check in the edit/diff action, without another planning or test stage.
"""
BASELINE_EDIT = "- Apply the minimal necessary fix or feature directly to the source files using `edit_file` or `write_file`."
BASELINE_SHELL_EDIT = "- Apply the minimal necessary fix or feature directly to the source files using `run_command` with a short quoted Python heredoc."
BASELINE_IMPORT_CHECK = """### 3. One Quick Import Check (No Tests)
- After the edit, run ONE quick check that the changed code still imports or compiles: `python3 -c 'import <module>'` (e.g. `python3 -c 'import pkg.sub.module'`) or `python3 -m py_compile <file>`.
- This check is your verification: it replaces instruction 3 in the task's Instructions list (targeted tests or inline assertions). Do NOT run pytest or unittest and do not write reproduction scripts or assertions: the hidden tests check the behaviour.
- If the check fails because of your edit, correct the edit and run the check once more. If the import fails in code you did not change, run `python3 -m py_compile <file>` on your changed file instead.
"""
BASELINE_BEHAVIOR_CHECK = """### 3. One Bounded Behavior Check
- After the first coherent source edit, choose ONE cheap check of the literal required behavior: the nearest existing relevant test node/file, or a direct public call with an assertion of the required result and one neighboring/default case. Use the existing environment; do not build elaborate fixtures. Scratch code belongs in /tmp, outside the implementation patch.
- Bound the check with `timeout 20s`. Preserve its actual exit code, including when printing a short output tail. Successful import alone does not demonstrate correct behavior.
- If the check demonstrates a source regression, correct the implementation once and rerun the same check. If an untouched dependency/fixture prevents the check or it times out, stop that setup path, compile the changed Python file once and submit the coherent repair. Do not install dependencies, modify tests/configuration, build mocks or start another check route.
"""
BASELINE_INLINE_CHECK = """### 3. One Bounded Behavior Check
- After the coherent source edit, use run_command for ONE inline Python check of the actual modified public function: assert the literal required result and one neighboring/default case in the same command. Use a quoted heredoc under `timeout 20s python3 -`, or one already-known relevant existing test node under `timeout 20s`. Do not search for a test route now.
- Use only inputs and dependencies already available. Do not create any scratch/reproduction/test files, fixtures, mocks or network requests. If the check would require any of them, compile the changed Python file once instead and submit. Do not use write_file to prepare verification.
- Let incorrect results and exceptions produce a nonzero exit code. Do not catch an error and print success, rewrite the tested function in the check, or pipe away the failure status. A print-only result is not verification.
- Correct the source once only if this check exposes your implementation error, then rerun the identical command. A timeout, unavailable dependency, fixture problem or erroneous probe ends that route; compile once and submit without constructing another check. After the check, proceed directly to section 4 without cleanup or new exploration.
"""
BASELINE_EDIT_FIRST = """## Task Workflow Precedence
Use the reported problem and repository source as the starting evidence. The task's suggestion to reproduce the bug first is replaced by this workflow: locate the relevant implementation, edit it, then perform the single check in section 3. Do not execute a reproducer or build a verification setup before the first coherent source edit. Read enough of the affected source to connect the repair to its caller; then edit rather than expanding the search for a reproducer.

"""
BASELINE_INLINE_ONLY_CHECK = BASELINE_INLINE_CHECK.replace(
    "Use a quoted heredoc under `timeout 20s python3 -`, or one already-known relevant existing test node under `timeout 20s`. Do not search for a test route now.",
    "Use a quoted heredoc under `timeout 20s python3 -`. Do not invoke pytest or unittest, even for an existing test node, and do not search for a test route now.",
)
BASELINE_VERIFICATION_REPLACEMENTS = {
    "apply the solution, run one import check, and submit.": "apply the solution, run one bounded behavior check, and submit.",
    BASELINE_IMPORT_CHECK: BASELINE_BEHAVIOR_CHECK,
    "- Run `git status --short; <import check>` as one command. Once the import check passes (or cannot run) and a source file you edited is listed:": "- After the check above, run `git status --short` once. If a source file you edited is listed:",
    "- After your edit: one import check, a correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.": "- After your edit: one bounded behavior check, one evidenced correction if needed, then `submit_patch`. Do not start new exploration after your 20th tool call.",
    "- **NEVER run pytest or unittest**, not even on a single test file: after the edit, the import check from section 3 is the only check.": "- Do not run broad test suites or repeated fixture/setup attempts. Section 3 is the only verification route; an existing targeted test is read-only.",
}


def completed_source(run: Path) -> dict[str, Any]:
    """Require immutable completed development evidence before using a research ancestor."""
    plan = json.loads((run / "run.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    if metrics["status"] != "done" or metrics["incomplete"]:
        raise ValueError("Alpha ancestry requires a complete run")
    if plan["eval_protocol"] != "external_dev":
        raise ValueError("Alpha ancestry requires permitted external development feedback")
    if tree_digest(run / "config/submission") != plan["candidate_sha256"]:
        raise ValueError("Research ancestor package changed")
    return {
        "experiment": run.name,
        "method": plan["method"],
        "variant": plan["variant"],
        "candidate_sha256": plan["candidate_sha256"],
        "run_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
    }


def build_alpha(variant: str, output: Path, references: list[Path]) -> Path:
    """Freeze generic trace-derived policies; task IDs, labels and examples stay outside."""
    if variant not in VARIANTS:
        raise ValueError("Unknown alpha variant")
    if not references:
        raise ValueError("Alpha requires declared completed development ancestry")
    ancestry = [completed_source(run) for run in references]
    submission = output / "submission"
    (submission / "prompts").mkdir(parents=True, exist_ok=False)
    (submission / "configs").mkdir()
    sampling = {
        "temperature": 0.2,
        "top_p": 0.95,
        "max_output_tokens": 3072 if variant == "fast" else 4096,
        "thinking_config": {
            "include_thoughts": True,
            "thinking_budget": 512 if variant == "fast" else 2048 if variant == "deep" else 1024,
        },
    }
    verification = (
        TEST
        if variant == "test"
        else ADAPTIVE
        if variant in {"adaptive", "fast", "deep"}
        else IMPORT
    )
    (submission / "prompts/system.md").write_text(
        POLICY.format(contract="" if variant == "import" else CONTRACT, verification=verification)
    )
    (submission / "agent.yaml").write_text(
        agent("alpha_" + variant, "prompts/system.md", BASIC_TOOLS)
    )
    (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    budgets = EVALUATION_BUDGETS["six-minute"]
    (submission / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": budgets}, sort_keys=False)
    )
    write_json(
        output / "candidate_source.json",
        {
            "method": "alpha-agent",
            "variant": variant,
            "parent_exp": references[0].name,
            "campaign": "alpha-360-v1",
            "source_references": ancestry,
            "hypothesis": "A compact complete-repair loop combining observed useful behavior can retain successful fixes and reduce time spent on schema/setup/termination errors",
            "single_change": "Bundled generic complete-repair policy, six stock tools, one verification route, single terminal submission and explicit generation settings; alpha family variants ablate visible contract, verification and thinking allowance",
            "sampling": sampling,
            "stage_sampling": {},
            "evaluation_budgets": budgets,
            "budget_profile": "six-minute",
            "compatibility_requirements": {"stock_workspace_only": True},
            "candidate_sha256": tree_digest(submission),
            "submission_files": tree_hashes(submission),
            "compatibility_limitations": [
                "New Kaggle ADK policy synthesis; not a native public-agent reproduction",
                "A prompt-only 240-second finish target is not an enforced deadline or measured global runtime guarantee",
                "Adaptive development search needs contemporaneous controls, retained-case review and full external317 confirmation",
                "Real four-L4 runtime, memory and global reserve remain unverified",
            ],
        },
        exclusive=True,
    )
    return submission


def reallocate_candidate(source: Path, output: Path, variant: str, *, parent_exp: str) -> Path:
    """Change only declared task allocation and matching prompt wording in a frozen package."""
    metadata = json.loads((source / "candidate_source.json").read_text())
    original = source / "submission"
    digest = tree_digest(original)
    if digest != metadata["candidate_sha256"]:
        raise ValueError("Budget reference package changed")
    submission = output / "submission"
    shutil.copytree(original, submission)
    budgets = EVALUATION_BUDGETS["six-minute"]
    (submission / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": budgets}, sort_keys=False)
    )
    replacements = {
        "270 virtual L4 seconds, 45 counted tools and 80 model turns": "360 virtual L4 seconds, 40 counted tools and 60 model turns",
        "240 virtual L4 seconds, 40 counted tools and 60 model turns": "360 virtual L4 seconds, 40 counted tools and 60 model turns",
        "command cap remains 300 seconds": "command cap is 60 seconds",
        "about 4.5 minutes and 45 tool calls": "about 6 minutes and 40 tool calls",
        "about 4 minutes and 40 tool calls": "about 6 minutes and 40 tool calls",
        "shared session\nbudget is 240 seconds": "shared session\nbudget is 360 seconds",
        "Session budget: 240 seconds": "Session budget: 360 seconds",
        "## Budget: 40 tool calls, 4 minutes": "## Budget: 40 tool calls, 6 minutes",
        "at most 40 tool calls and 4 minutes": "at most 40 tool calls and 6 minutes",
    }
    for path in (submission / "prompts").glob("*.md"):
        text = path.read_text()
        for before, after in replacements.items():
            text = text.replace(before, after)
        path.write_text(text)
    metadata.update(
        parent_exp=parent_exp,
        variant=variant,
        campaign="alpha-360-v1",
        evaluation_budgets=budgets,
        budget_profile="six-minute",
        single_change="360-second session allocation and matching declared budget wording; tools, workflow and sampling retained",
        budget_parent_sha256=digest,
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_generation_fork(
    source_run: Path,
    output: Path,
    variant: str,
    *,
    max_output_tokens: int,
    thinking_budget: int,
) -> Path:
    """Reduce a completed single-agent policy's generation allowance at matched task caps."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    metadata = json.loads((source / "candidate_source.json").read_text())
    path = source / "submission/configs/sampling.yaml"
    sampling = yaml.safe_load(path.read_text())
    if metadata.get("stage_sampling") or sampling != metadata.get("sampling"):
        raise ValueError("Generation fork requires one recorded root sampling configuration")
    if not 0 <= thinking_budget < max_output_tokens <= sampling["max_output_tokens"]:
        raise ValueError("Generation fork must reduce output while retaining answer capacity")
    if thinking_budget > sampling["thinking_config"]["thinking_budget"]:
        raise ValueError("Generation fork must not increase the thinking allowance")
    submission = reallocate_candidate(source, output, variant, parent_exp=source_run.name)
    metadata = json.loads((output / "candidate_source.json").read_text())
    parent_sampling = json.loads(json.dumps(sampling))
    sampling["max_output_tokens"] = max_output_tokens
    sampling["thinking_config"]["thinking_budget"] = thinking_budget
    (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    metadata.update(
        campaign="generation-room360-v1",
        source_references=[ancestry],
        generation_parent_sampling=parent_sampling,
        sampling=sampling,
        hypothesis="A smaller root output allowance, with optional thinking reduction, leaves more prompt room and may reduce overshooting-call cost without changing the repair workflow",
        single_change="Normalize session caps to the common 360-second profile, then reduce root output and optionally thinking allowance; keep tools, verification, workflow and other sampling unchanged",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata)
    return submission


def build_temperature_fork(
    source_run: Path, output: Path, variant: str, *, temperature: float
) -> Path:
    """Change only root sampling temperature in an immutable completed single-agent package."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    sampling = yaml.safe_load((original / "configs/sampling.yaml").read_text())
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    if (
        metadata.get("stage_sampling")
        or sampling != metadata.get("sampling")
        or "sub_agents" in fields
        or fields.get("agent_class", yaml.ScalarNode("", "LlmAgent")).value != "LlmAgent"
        or fields.get("generate_content_config", yaml.ScalarNode("", "")).value
        != "configs/sampling.yaml"
    ):
        raise ValueError("Temperature fork requires one recorded root LlmAgent sampling config")
    if not math.isfinite(temperature) or not 0 <= temperature < sampling["temperature"]:
        raise ValueError("Temperature fork must strictly lower a finite nonnegative temperature")
    submission = output / "submission"
    shutil.copytree(original, submission)
    parent_sampling = json.loads(json.dumps(sampling))
    sampling["temperature"] = temperature
    (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="temperature360-v1",
        source_references=[ancestry],
        temperature_parent_sampling=parent_sampling,
        sampling=sampling,
        hypothesis="Lower root sampling temperature may reduce observed unstable semantic and edit trajectories without changing the repair policy or allocation",
        single_change="Lower only root sampling temperature; retain all prompts, tools, top_p, output/thinking allowances, workflow and task caps",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_thought_history_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Hide prior thoughts through supported YAML while retaining the reasoning allowance."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    sampling = yaml.safe_load((original / "configs/sampling.yaml").read_text())
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    thinking = sampling.get("thinking_config", {})
    if (
        metadata.get("stage_sampling")
        or sampling != metadata.get("sampling")
        or "sub_agents" in fields
        or fields.get("agent_class", yaml.ScalarNode("", "LlmAgent")).value != "LlmAgent"
        or fields.get("generate_content_config", yaml.ScalarNode("", "")).value
        != "configs/sampling.yaml"
        or thinking.get("include_thoughts") is not True
        or not isinstance(thinking.get("thinking_budget"), int)
        or isinstance(thinking["thinking_budget"], bool)
        or thinking["thinking_budget"] <= 0
        or str(thinking.get("thinking_level", "")).lower() == "none"
    ):
        raise ValueError(
            "Thought history fork requires one recorded root with enabled positive thinking"
        )
    submission = output / "submission"
    shutil.copytree(original, submission)
    parent_sampling = json.loads(json.dumps(sampling))
    thinking["include_thoughts"] = False
    (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="thought-history360-v1",
        source_references=[ancestry],
        thought_history_parent_sampling=parent_sampling,
        compatibility_requirements=metadata.get("compatibility_requirements", {})
        | {
            "single_stage_issue": True,
            "thought_history_omitted": {"thinking_budget": thinking["thinking_budget"]},
        },
        sampling=sampling,
        hypothesis="Omitting prior thoughts from official ADK history while retaining internal reasoning may reduce repeated deliberation, context growth and compaction overhead; retention and complete cost require matched execution",
        single_change="Set only root thinking_config.include_thoughts=false through permitted YAML; preserve positive thinking budget, output allowance, prompts, tools, sampling and shared caps. The pinned compiler retains enabled reasoning while stripping thought parts/history",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_boundary_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Test generic interaction/type checks in a completed alpha policy without extra stages."""
    ancestry = completed_source(source_run)
    if ancestry["method"] != "alpha-agent":
        raise ValueError("Boundary fork requires a completed alpha policy")
    source = source_run / "config"
    marker = "Preserve exact public names, signatures, return types, defaults and error messages."
    text = (source / "submission/prompts/system.md").read_text()
    if text.count(marker) != 1 or BOUNDARIES in text:
        raise ValueError("Boundary fork requires one unchanged policy insertion point")
    submission = reallocate_candidate(source, output, variant, parent_exp=source_run.name)
    path = submission / "prompts/system.md"
    path.write_text(path.read_text().replace(marker, BOUNDARIES + "\n" + marker, 1))
    metadata = json.loads((output / "candidate_source.json").read_text())
    metadata.update(
        campaign="alpha-boundaries360-v1",
        source_references=[ancestry],
        hypothesis="A short option-interaction and canonical-type/default-branch check reduces repeated incomplete repairs while retaining successful source fixes",
        single_change="Add generic branch-interaction, return/default, canonical-type and exception/warning-class review instructions to the existing action loop; retain tools, stages, sampling and common six-minute caps",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata)
    return submission


def build_payload_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Remove duplicated instruction payload while requiring complete SDK user delivery."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    metadata = json.loads((source / "candidate_source.json").read_text())
    original = source / "submission"
    node = yaml.compose((original / "agent.yaml").read_text())
    if not isinstance(node, yaml.MappingNode):
        raise ValueError("Payload fork requires a root agent mapping")
    fields = {key.value: value.value for key, value in node.value}
    if (
        metadata.get("stage_sampling")
        or "sub_agents" in fields
        or fields.get("include_contents", "default") != "default"
    ):
        raise ValueError("Payload fork requires one root agent with default user contents")
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    if budgets != EVALUATION_BUDGETS["six-minute"]:
        raise ValueError("Payload fork requires the matched six-minute budget profile")
    text = (original / "prompts/system.md").read_text()
    if text.count(PAYLOAD_BLOCK) != 1:
        raise ValueError("Payload fork requires one exact issue/hints instruction block")
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(text.replace(PAYLOAD_BLOCK, "", 1))
    requirements = metadata.get("compatibility_requirements", {}) | {"single_user_payload": True}
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="single-payload360-v1",
        source_references=[ancestry],
        hypothesis="Removing the repeated full issue and hints from the system instruction preserves their SDK user copy while reducing initial and growing context pressure",
        single_change="Remove only the issue/hints template block from the root instruction; retain complete SDK user input, tools, skills, workflow, sampling and six-minute caps",
        compatibility_requirements=requirements,
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_finish_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Clarify the official filtered-patch response without changing repair behavior."""
    ancestry = completed_source(source_run)
    if ancestry["method"] != "alpha-agent":
        raise ValueError("Finish fork requires a completed alpha policy")
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    if budgets != EVALUATION_BUDGETS["six-minute"]:
        raise ValueError("Finish fork requires the matched six-minute budget profile")
    marker = "Check get_status once after the first source repair, or earlier if budget is"
    text = (original / "prompts/system.md").read_text()
    if (
        metadata.get("stage_sampling")
        or text.count(marker) != 1
        or text.count(ORIGINAL_FINISH) != 1
        or FILTERED_FINISH in text
    ):
        raise ValueError("Finish fork requires one unchanged alpha termination section")
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(
        text.replace(marker, FILTERED_FINISH + "\n" + marker, 1).replace(
            ORIGINAL_FINISH, CONDITIONAL_FINISH, 1
        )
    )
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="filtered-finish360-v1",
        source_references=[ancestry],
        hypothesis="Explaining the official filtered-patch counts avoids post-submission discrepancy loops without removing valid source repairs",
        single_change="Add the filtered submit_patch response contract and explicit nonempty/empty-patch termination branches; retain tools, verification, stages, sampling and six-minute caps",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_verification_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Replace import-only checking with one behavioral route in a completed alpha loop."""
    ancestry = completed_source(source_run)
    if ancestry["method"] != "alpha-agent":
        raise ValueError("Verification fork requires a completed alpha policy")
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    if budgets != EVALUATION_BUDGETS["six-minute"]:
        raise ValueError("Verification fork requires the matched six-minute budget profile")
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value.value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    text = (original / "prompts/system.md").read_text()
    if (
        metadata.get("stage_sampling")
        or "sub_agents" in fields
        or text.count(IMPORT) != 1
        or ADAPTIVE in text
    ):
        raise ValueError("Verification fork requires one root import-only policy")
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(text.replace(IMPORT, ADAPTIVE, 1))
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="boundary-behavior360-v1",
        source_references=[ancestry],
        hypothesis="One bounded behavioral check can catch contract/default/neighbor regressions that survive import-only verification without adding a separate stage",
        single_change="Replace only the import verification paragraph with one adaptive 20-second public behavior or existing-test route and at most one evidenced correction; retain boundary review, tools, stages, sampling and six-minute caps",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_baseline_verification_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Test bounded behavioral verification while preserving a completed baseline loop."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    text = (original / "prompts/system.md").read_text()
    instruction = fields.get("instruction")
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or not isinstance(instruction, yaml.ScalarNode)
        or instruction.tag != "!include"
        or instruction.value != "prompts/system.md"
        or budgets != EVALUATION_BUDGETS["six-minute"]
        or any(text.count(marker) != 1 for marker in BASELINE_VERIFICATION_REPLACEMENTS)
        or BASELINE_BEHAVIOR_CHECK in text
    ):
        raise ValueError("Behavior fork requires a root six-minute baseline import policy")
    for marker, replacement in BASELINE_VERIFICATION_REPLACEMENTS.items():
        text = text.replace(marker, replacement, 1)
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(text)
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="baseline-behavior360-v1",
        source_references=[ancestry],
        hypothesis="A bounded public behavior or existing-test check may detect incorrect repairs that pass import while retaining the baseline's fast localization and edit loop",
        single_change="Replace only the baseline import-only verification route and its repeated instructions with one 20-second behavior check and at most one evidenced correction; retain every tool, localization/repair instruction, root sampling, official compactor and six-minute cap",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_baseline_inline_fork(
    source_run: Path, output: Path, variant: str, *, edit_first: bool = False
) -> Path:
    """Replace a completed baseline check route and separately isolate edit precedence."""
    ancestry = completed_source(source_run)
    original = source_run / "config/submission"
    metadata = json.loads((original.parent / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    instruction = fields.get("instruction")
    text = (original / "prompts/system.md").read_text()
    marker = "## Core Objective: Fast, Minimal, and Precise Fixes"
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or not isinstance(instruction, yaml.ScalarNode)
        or instruction.tag != "!include"
        or instruction.value != "prompts/system.md"
        or budgets != EVALUATION_BUDGETS["six-minute"]
        or text.count(BASELINE_BEHAVIOR_CHECK) != 1
        or text.count(marker) != 1
        or BASELINE_INLINE_CHECK in text
        or BASELINE_EDIT_FIRST in text
    ):
        raise ValueError("Inline fork requires a root six-minute baseline behavior policy")
    text = text.replace(BASELINE_BEHAVIOR_CHECK, BASELINE_INLINE_CHECK, 1)
    if edit_first:
        text = text.replace(marker, BASELINE_EDIT_FIRST + marker, 1)
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(text)
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="baseline-inline360-v1",
        source_references=[ancestry],
        hypothesis="Inline true-result verification without new scratch files or fixtures may retain behavioral corrections while reducing probe setup, misleading success and cleanup loops",
        single_change="Replace only the behavior-check section with one existing-environment inline assertion or known test node; retain tools, localization, repair, sampling, official compactor and six-minute caps",
        edit_first_precedence=edit_first,
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    if edit_first:
        metadata["hypothesis"] += (
            "; a separate matched inline arm isolates explicit edit-before-reproduction precedence"
        )
        metadata["single_change"] += (
            "; add an explicit edit-first precedence paragraph, compared separately against the otherwise identical inline arm"
        )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_baseline_check_route_fork(
    source_run: Path, output: Path, variant: str, *, route: str
) -> Path:
    """Separate edit precedence from behavioral verification and its test alternative."""
    if route not in {"import-edit-first", "inline-only"}:
        raise ValueError("Unknown baseline check route")
    ancestry = completed_source(source_run)
    original = source_run / "config/submission"
    metadata = json.loads((original.parent / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    instruction = fields.get("instruction")
    text = (original / "prompts/system.md").read_text()
    marker = "## Core Objective: Fast, Minimal, and Precise Fixes"
    targeted = BASELINE_VERIFICATION_REPLACEMENTS[
        "- **NEVER run pytest or unittest**, not even on a single test file: after the edit, the import check from section 3 is the only check."
    ]
    valid_route = (
        text.count(BASELINE_IMPORT_CHECK) == 1
        and BASELINE_EDIT_FIRST not in text
        and BASELINE_BEHAVIOR_CHECK not in text
        and BASELINE_INLINE_CHECK not in text
        if route == "import-edit-first"
        else text.count(BASELINE_INLINE_CHECK) == 1
        and text.count(BASELINE_EDIT_FIRST) == 1
        and text.count(targeted) == 1
        and BASELINE_IMPORT_CHECK not in text
        and BASELINE_BEHAVIOR_CHECK not in text
    )
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or not isinstance(instruction, yaml.ScalarNode)
        or instruction.tag != "!include"
        or instruction.value != "prompts/system.md"
        or budgets != EVALUATION_BUDGETS["six-minute"]
        or text.count(marker) != 1
        or BASELINE_INLINE_ONLY_CHECK in text
        or not valid_route
    ):
        raise ValueError("Check-route fork requires a matching root six-minute baseline policy")
    if route == "import-edit-first":
        text = text.replace(marker, BASELINE_EDIT_FIRST + marker, 1)
        hypothesis = "Edit-first precedence may retain coherent repairs while avoiding reproduction setup under the cheaper import-only baseline verification policy"
        change = "Add only the exact edit-first precedence paragraph; preserve the baseline import route and all other solver bytes"
    else:
        text = text.replace(BASELINE_INLINE_CHECK, BASELINE_INLINE_ONLY_CHECK, 1)
        text = text.replace(
            targeted,
            "- Do not run pytest or unittest. Section 3's inline assertion or compile fallback is the only verification route; do not create or modify tests/configuration.",
            1,
        )
        hypothesis = "Removing the existing-test alternative may reduce repeated or uncapped test routes while preserving literal public-call assertions and edit-first repair"
        change = "Remove only the existing-test alternative and its repeated permission; retain inline assertions, compile fallback, edit-first precedence and all other solver bytes"
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(text)
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="baseline-check-route360-v1",
        source_references=[ancestry],
        hypothesis=hypothesis,
        single_change=change,
        check_route=route,
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_tool_argument_fork(
    source_run: Path, output: Path, variant: str, *, shell_edits: bool = False
) -> Path:
    """Retain a baseline repair policy while testing argument recovery or shell edits."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    yaml_path = original / "agent.yaml"
    node = yaml.compose(yaml_path.read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    tools_node = fields.get("tools")
    tools = (
        [item.value for item in tools_node.value]
        if isinstance(tools_node, yaml.SequenceNode)
        else []
    )
    text = (original / "prompts/system.md").read_text()
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or not {"read_file", "run_command", "edit_file", "write_file"}.issubset(tools)
        or budgets != EVALUATION_BUDGETS["six-minute"]
        or text.count(BASELINE_EDIT) != 1
        or TOOL_ARGUMENTS in text
    ):
        raise ValueError("Tool argument fork requires a root six-minute baseline workspace policy")
    yaml_text = yaml_path.read_text()
    if shell_edits:
        for name in ("edit_file", "write_file"):
            line = f"  - {name}\n"
            if tools.count(name) != 1 or yaml_text.count(line) != 1:
                raise ValueError("Shell edit fork requires unique canonical tool declarations")
            yaml_text = yaml_text.replace(line, "", 1)
        text = text.replace(BASELINE_EDIT, BASELINE_SHELL_EDIT, 1)
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(
        TOOL_ARGUMENTS + (SHELL_EDITS if shell_edits else EDIT_ARGUMENTS) + "\n" + text
    )
    if shell_edits:
        (submission / "agent.yaml").write_text(yaml_text)
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="tool-arguments360-v1",
        source_references=[ancestry],
        hypothesis="Observed malformed edit payload loops may be reduced while retaining the fast baseline's repair and verification policy",
        single_change=(
            "Remove only edit_file/write_file declarations and replace their edit instruction with a quoted Python command route; add argument/atomic syntax guidance, retaining reads, other tools, repair policy, sampling and caps"
            if shell_edits
            else "Prepend generic exact tool-field and one-error shell-recovery guidance; retain every tool, repair/verification instruction, sampling and cap"
        ),
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def build_literal_edit_fork(source_run: Path, output: Path, variant: str) -> Path:
    """Test literal/count guidance without changing the completed shell edit package."""
    ancestry = completed_source(source_run)
    source = source_run / "config"
    original = source / "submission"
    metadata = json.loads((source / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    node = yaml.compose((original / "agent.yaml").read_text())
    fields = (
        {key.value: value for key, value in node.value}
        if isinstance(node, yaml.MappingNode)
        else {}
    )
    tools_node = fields.get("tools")
    tools = (
        [item.value for item in tools_node.value]
        if isinstance(tools_node, yaml.SequenceNode)
        else []
    )
    text = (original / "prompts/system.md").read_text()
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or "sub_agents" in fields
        or "skills" in fields
        or not {"read_file", "run_command", "submit_patch"}.issubset(tools)
        or {"edit_file", "write_file"}.intersection(tools)
        or budgets != EVALUATION_BUDGETS["six-minute"]
        or not text.startswith(TOOL_ARGUMENTS + SHELL_EDITS + "\n")
        or text.count(BASELINE_SHELL_EDIT) != 1
        or BASELINE_EDIT in text
        or LITERAL_EDITS in text
    ):
        raise ValueError("Literal edit fork requires an unchanged six-minute shell baseline")
    submission = output / "submission"
    shutil.copytree(original, submission)
    (submission / "prompts/system.md").write_text(LITERAL_EDITS + "\n" + text)
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="literal-edits360-v1",
        source_references=[ancestry],
        hypothesis="Generic delimiter selection and all-replacement checks may prevent observed shell syntax failures and silently disconnected repairs",
        single_change="Prepend literal delimiter, every-replacement-count and pre-write parse/call-site guidance; retain every shell/read tool, repair/import policy, sampling and six-minute cap",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission
