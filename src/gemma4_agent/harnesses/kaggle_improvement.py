import ast
import json
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.candidates import BASIC_TOOLS, agent
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS, METHODS
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

PARENTS = dict(zip(METHODS, range(64, 72), strict=True))
STRATEGIES = {
    "mini-swe-agent": "Use a thin action loop. Locate the named implementation, apply one small causal fix, verify the exact scenario. Batch related read-only observations in one command when this saves model calls.",
    "live-swe-agent": "Use an adaptive loop. After two observations contradict a hypothesis, change it. A temporary helper is useful only if it replaces repeated inspection; put it in scratch, then return to the implementation.",
    "swe-agent": "Use precise navigation and exact edits. Inspect the responsible function and one relevant caller. A mismatched edit requires a fresh source window, never a repeated guessed block. Check signatures, exports and error conventions.",
    "agentless": "Localize file and function together, then implement and validate. Start with the issue's explicit identifiers. Keep a short file:function:cause note. Do not spend separate stages paraphrasing the issue.",
    "openhands": "Use CodeAct: one causal hypothesis, one executable action, inspect the observation. Prefer a direct implementation fix once the cause is visible. Spend verification on a boundary case rather than elaborate fixture setup.",
    "opencode": "Use repository conventions as evidence. Inspect the nearest sibling implementation and the relevant existing test. Preserve exact public names, defaults, exports and error messages. Prefer one verified change over repeated planning.",
    "qwen-code": "Use a three-step plan: locate, implement, verify. Ground every API and tool name in its actual definition/schema. Reuse prior observations and revise the causal hypothesis when a concrete check contradicts it.",
    "baseline": "Take the literal issue scenario seriously. Locate the function and its siblings, repair the actual wrong output, and verify the public entry point plus the nearest boundary. Do not replace the reported requirement with a remembered upstream fix.",
}
POLICY = """Resolve the repository issue supplied in the user message. Work from source evidence.
{strategy}

You have 240 seconds of model/tool time, 40 counted tools and 60 turns. Keep notes to one sentence. Aim for an applied source fix within the first 6 useful actions; this is a guide, not a reason to invent a patch. At half the budget, prioritize the best evidenced implementation change. Reserve the last 40 seconds for a narrow check and submission.

Use literal issue identifiers and inspect bounded source windows. Read the nearest caller, public export and visible test when required by the change. Preserve sibling conventions, signatures, default behavior and exact exception messages. Test the precise failing input plus one neighboring case; a passing unrelated test is insufficient.

Tests, dependency files and test/build configuration are evidence, not repair targets. A configuration snippet in the issue is reproducer input: keep it in /tmp, never replace the project's pyproject.toml with it. Root conftest.py and pytest.ini are pre-existing harness scaffold. Their presence in submit_patch is expected; do not clean them up or compare file counts.

{tools}

For verification use one existing relevant test/node or an inline /tmp reproducer. Bound commands, inspect the exit code and short stderr tail. After a fixture/import/collection error, choose an available causal check; do not reinstall packages or repeatedly repair test setup. If a check exposes a source regression, revise the source hypothesis and retest that check once.

Review syntax and the source diff once. Call submit_patch once when ready. A status=ok submission is final even if it mentions scaffold files: reply "Submitted." and end immediately, with no further tool calls. Never submit repeatedly. An applied coherent source patch is preferable to exhausting the budget on another search.
"""
SKILL_POLICY = """All workspace operations use run_skill_script. Its skill_name is the string "workbench", file_path is the string "scripts/tools.py", and args is an array of plain strings. No extra quote characters inside an argument. Example: args=["locate","symbol_name","error text"]. The available actions are:
- ["locate", "identifier", "second identifier"]: ranked source/test hits with small source windows; strings beginning with -- are literal queries.
- ["open", "relative/path.py", "symbol_or_line", "60"]: numbered source window. Use the observed path, not a guessed filename.
- ["edit", "relative/path.py", "exact old block", "new block"]: unique exact replacement; invalid Python and protected test/config edits are rejected without mutation. Prefer small blocks rather than a function rewrite.
- ["create", "relative/new_module.py", "Python content"]: create a required implementation module with a syntax check. Existing files and protected test/config paths are rejected.
- ["scratch", "repro.py", "Python content"] then ["exec", "python /tmp/repro.py"]: a temporary reproduction outside the repository.
- ["exec", "shell command"]: repository-root command capped at 30 seconds, with short output and exit code. Protected test/config changes are restored to their original state. Repeating the same command against the same source twice yields a warning; use a new hypothesis.
- ["review"]: source syntax and diff stat. It does not run tests.
Use get_status only when the remaining session budget is unclear. Tool names are the provided schemas; workbench is a skill name, not a function name."""
BUILTIN_POLICY = """Only registered function calls execute tools. run_command starts a fresh subshell at repository root. read_file/edit_file/write_file accept repository paths, not /tmp; create /tmp reproductions through run_command. Use exact edit_file old_string/new_string from a freshly observed small block. Read at most 60 lines. Never rewrite an entire source file for a local fix. Batch related shell reads or checks, cap tests with timeout 30s, and print only a short log tail. Use get_status only when needed to check budget or the final diff."""
SKILL = """---
name: workbench
description: Compact repository localization, exact syntax-safe edits, scratch reproductions and bounded verification with protected test/config restoration
---

Call run_skill_script with skill_name="workbench", file_path="scripts/tools.py", args as plain strings.
Actions: locate terms; open path symbol-or-line count; edit path exact-old new; create path content;
scratch filename content; exec command; review. Scratch files are under /tmp.
The command timeout is 30 seconds. Test/build configuration changes made by exec
are restored, preserving initial harness scaffold. Exact edits never use fuzzy
replacement and reject invalid Python. Review checks syntax, not behavior.
"""

RETAINED_CONTRACT = """

Repair contract:
Use the literal public behavior in the issue as the acceptance obligation: exact
names, return values, exception text, signatures and defaults. Before changing a
branch, inspect the nearest caller or sibling and preserve its previous behavior.
A check must assert the required output, not merely the absence of an exception.
For new configuration options, follow the sibling option through metadata,
defaults and consuming code. For generated code, execute the generated example.

Read only a located source window, specifying both start_line and end_line to
read_file (at most 60 lines). Combine related read-only shell observations when
their paths are already known. After one failed fixture/import setup, use a small
available check instead of building mocks or repeatedly configuring the runner.
Keep temporary scripts and reproducer configuration in /tmp. Never overwrite
pyproject.toml, test files or the pre-existing root conftest.py/pytest.ini.
Do not repair the test environment. Preserve its existing scaffold in the diff.
"""

COMMAND_CONTRACT = """

Workspace action contract:
Use only run_command for source navigation, editing and verification. Its sole
argument is command, a plain shell string. Do not surround argument values with
Markdown backticks. The other available functions are get_status and submit_patch.
Use one executable command per response and inspect its actual result.

Search literal identifiers with grep -nF -- and inspect a bounded source window
with sed -n. Batch related read-only observations when their paths are known.
For an edit, use a short Python heredoc: read the observed source, assert that the
exact old block occurs once, replace it, parse the candidate with ast.parse for
Python, then write it. For a required new module, parse its content before writing.
If the exact block or syntax check fails, inspect and correct the payload once;
do not repeat unchanged commands or switch to a guessed whole-file rewrite.

Use the literal public behavior in the issue as the acceptance obligation: exact
names, return values, exception text, signatures and defaults. Inspect the nearest
caller or sibling and preserve its previous behavior. A check must assert the
required output, not merely the absence of an exception. Execute generated code.

Keep scripts and reproducer configuration in /tmp. Leave existing tests,
dependencies and test/build configuration unchanged. Preserve the pre-existing
root conftest.py and pytest.ini scaffold. Read existing tests as evidence.
After one failed fixture/import setup, choose a small available causal check.
Bound exploratory tests with timeout 30s, capture the exit code and print a short
log tail. Apply the best evidenced implementation fix before further exploration.
Call submit_patch once when ready, then reply Submitted and end immediately.
"""

COMMAND_WORKBENCH_CONTRACT = """

Guarded shell workspace:
At the start, load the command-workbench skill and run its scripts/bootstrap.py
once with run_skill_script. Omit args. This installs /tmp/gemma-tools.py.
After installation, all workspace actions use run_command with a plain command
string. Do not call run_skill_script again. Keep observations and notes short.

Read: python /tmp/gemma-tools.py open source.py 40 30
Locate: python /tmp/gemma-tools.py locate 'literal_identifier' 'error text'
Source windows are plain numbered text with a 12-character file SHA. To replace
an observed inclusive line range, use a command with a heredoc:
python /tmp/gemma-tools.py replace source.py START END OBSERVED_SHA <<'PY'
replacement source lines, preserving the original indentation
PY
Copy the actual SHA and line numbers from a fresh read. The replacement contains
source only, without line-number labels. End it with a newline. A stale file SHA,
invalid Python or protected test/config path is rejected without mutation.
Create a required module with create relative/path.py and a source heredoc.
For checks, use exec 'one shell command'; it caps execution and restores protected
test/config files. Keep reproductions in /tmp. A corrected scratch reproducer may
rerun the same command. Review uses python /tmp/gemma-tools.py review.

Apply the implementation fix as soon as its cause is established, before creating
elaborate mocks or fixtures. Verify the literal output and one neighboring case.
Preserve exact public names, signatures, defaults and exception text. Execute
generated code rather than checking only its printed text.
If bootstrap fails, use direct run_command with an exact Python replacement and
ast.parse before writing. Preserve existing tests/config and harness scaffold.
Call submit_patch once when ready, then reply Submitted and end immediately.
"""

BUILTIN_ACTION_CONTRACT = """

Repair priorities:
Once source evidence identifies the wrong branch or missing behavior, apply the
smallest coherent implementation change before building another reproducer.
Preserve it when a check times out or fails to import: those results do not show
that the change is wrong. Revise or revert only when a concrete behavior check
demonstrates a regression. Check the literal required output and one neighboring
default or input, including the caller or public export affected by the change.

Use the six registered workspace functions only. No skill or invented script is
needed. read_file must specify filepath, start_line and end_line; read at most
60 lines. edit_file takes filepath, old_string and new_string. Copy a short exact
old block from the latest source, including its indentation. Argument values are
plain strings, without extra quotes or literal backslash-n in place of newlines.
If an edit reports no match, read that small source window and correct it once.
For a shell edit, assert a unique match and ast.parse the candidate before writing.
Quote Python heredoc delimiters so backticks and dollar signs stay literal.

Keep reproduction files in /tmp. Leave existing tests and configuration intact.
After one fixture/import/collection failure, switch to an available direct check
of the changed behavior. Run at most one bounded relevant test and one neighboring
check, with timeout 20s and a short log tail. Do not run a broad suite to decide
whether to keep a locally justified change. Then review the source diff and call
submit_patch once. A successful submission is final: reply Submitted and end.
"""

COMPLETE_REPAIR_CONTRACT = """

Repair procedure:
Read the literal issue requirements and the smallest relevant source windows.
Before the first edit, write one short visible note naming the required behavior
and all affected sites: implementation, caller, public export and option default
when applicable. Continue with the tool action in that same response; no separate
planning stage is needed. Prefer a complete coherent fix over a one-line change
that leaves a caller, return type, signature or default inconsistent. Preserve
exact error messages and existing behavior outside the requested change.

Apply the evidenced source repair before spending time on verification setup.
Use the six registered functions only. read_file takes filepath, start_line and
end_line; read at most 60 lines. edit_file takes filepath, old_string, new_string;
copy a short exact observed block, preserving indentation and actual newlines.
If the edit fails, reread the window and correct the payload once. write_file
accepts repository paths only; do not create scratch files or tests in the tree.
Leave tests, dependencies and test configuration unchanged, including the
pre-existing conftest.py and pytest.ini scaffold.

{verification}

After verification, inspect the source diff once and call submit_patch once.
End with Submitted after a successful submission. A verification setup failure
or timeout does not justify reverting an evidenced source repair. Change it only
when a concrete behavior result demonstrates that it is wrong. The shared session
budget is 240 seconds, 40 tools, 60 turns; commands are capped at 60 seconds.
"""
IMPORT_VERIFICATION = """Verify once with a single timeout 20s import command for the changed public
module or symbol. Do not run pytest, unittest, reproducers or inline assertions.
If importing fails only because an untouched dependency is unavailable, use one
py_compile command for the changed Python files and report the unverified behavior.
Do not install dependencies, create mocks or retry the same failing setup."""
TEST_VERIFICATION = """Verify once with a single timeout 20s command that imports the changed module
and runs the nearest existing relevant test node/file. Capture its exit code and
print only a short log tail. Do not create reproducers, mocks or install packages.
If collection/import fails because of untouched fixtures or dependencies, stop
verification and report the unverified behavior. If it reveals an actual source
regression, correct that source error once and rerun the same bounded check."""


def complete_repair_policy(submission: Path, *, import_only: bool) -> None:
    """Test complete API repairs with one bounded verification operation and no new stages."""
    original = (submission / "prompts/system.md").read_text()
    builtin_action_policy(submission)
    prompt = submission / "prompts/system.md"
    text = prompt.read_text()
    if "Execution contract:" in original:
        workflow = original.split("Execution contract:", 1)[0].strip()
        workflow = (
            workflow.replace(
                "After an old_string mismatch use repair-helper replace or re-read the indicated block;",
                "After an old_string mismatch re-read the indicated block;",
            )
            .replace(
                "Create a small task-specific helper only when it replaces several repeated searches or checks; keep temporary helpers under /tmp and run them with run_command.",
                "Keep observations short and use the registered workspace tools directly.",
            )
            .replace(
                "Repeated setup or fixture failures are a reason to use an inline check, not to rewrite the test environment.",
                "Follow the verification procedure below after setup or fixture failures.",
            )
        )
        workflow = workflow.replace("before refining the helper", "before further exploration")
    else:
        workflow = text.split("# Rules", 1)[0].strip()
        workflow = re.sub(r"(?m)^3\. Reproduce\.[^\n]*\n", "", workflow)
        workflow = re.sub(r"(?m)^5\. Verify\.[^\n]*\n", "", workflow)
        workflow = re.sub(r"(?m)^6\. Finish:[^\n]*\n?", "", workflow)
    workflow = workflow.replace(
        "apply a minimal fix, then run one small reproducer. A reproducer is optional when the defect is clear; do not spend the entire session building it.",
        "apply a complete coherent fix, then perform the verification below.",
    )
    contract = COMPLETE_REPAIR_CONTRACT.format(
        verification=IMPORT_VERIFICATION if import_only else TEST_VERIFICATION
    )
    repair = submission / "sub_agents/repair.yaml"
    independent = repair.exists() and re.search(
        r"(?m)^include_contents:\s*(?:none|'none'|\"none\")\s*$", repair.read_text()
    )
    handoff = (
        "\nIssue:\n{problem_description}\n\nIssue query plan:\n{query_plan?}\n"
        if independent
        else ""
    )
    prompt.write_text(workflow + contract + handoff)


def builtin_action_policy(submission: Path) -> None:
    """Retain the method workflow while removing optional skill dispatch and late repair loops."""
    retained_policy(submission, staged=False)
    prompt = submission / "prompts/system.md"
    text = prompt.read_text().replace(RETAINED_CONTRACT, "")
    text = "\n".join(
        line
        for line in text.splitlines()
        if not re.search(r"repair-helper|run_skill_script|load_skill(?:_resource)?", line)
    )
    prompt.write_text(text + BUILTIN_ACTION_CONTRACT)
    repair = submission / (
        "sub_agents/repair.yaml"
        if "agent_class: SequentialAgent" in (submission / "agent.yaml").read_text()
        else "agent.yaml"
    )
    config, count = re.subn(
        r"(?m)^tools:\n(?:[ \t]*- [^\n]+\n)+",
        "tools:\n" + "".join(f"- {tool}\n" for tool in BASIC_TOOLS),
        repair.read_text(),
    )
    if count != 1:
        raise ValueError("Expected one repair tool declaration")
    config = re.sub(r"(?m)^skills:\n(?:[ \t]*- [^\n]+\n)+", "", config)
    repair.write_text(config)
    if (submission / "skills").exists():
        shutil.rmtree(submission / "skills")


def retained_policy(submission: Path, *, staged: bool) -> None:
    """Keep the method's workflow while repairing context and acceptance obligations."""
    path = submission / "prompts/system.md"
    text = path.read_text()
    root_config = (submission / "agent.yaml").read_text()
    repair = submission / (
        "sub_agents/repair.yaml" if "agent_class: SequentialAgent" in root_config else "agent.yaml"
    )
    independent = re.search(
        r"(?m)^include_contents:\s*(?:none|'none'|\"none\")\s*$", repair.read_text()
    )
    if not independent:
        text = re.sub(r"\n(?:# )?Issue[^\n]*\n\n?\{problem_description\}\n?", "\n", text)
    text = re.sub(r"\n(?:# )?Hints[^\n]*\n\n?\{hints\?\}\n?", "\n", text)
    text = text.replace(
        "270 virtual L4 seconds, 45 counted tools and 80 model turns",
        "240 virtual L4 seconds, 40 counted tools and 60 model turns",
    ).replace("command cap remains 300 seconds", "command cap is 60 seconds")
    text = text.replace("about 4.5 minutes and 45 tool calls", "about 4 minutes and 40 tool calls")
    text = text.replace(
        "6. Finish: revert anything you changed under tests/ (`git checkout -- tests/ 2>/dev/null; git clean -fdq tests/ 2>/dev/null`), check `git diff --stat` lists only source files, then call submit_patch.",
        "6. Finish: inspect the source diff once, preserving the original harness scaffold.",
    )
    if staged:
        text = "\n".join(line for line in text.splitlines() if "submit_patch" not in line) + "\n"
        text += RETAINED_CONTRACT + (
            "\nThis repair stage cannot submit_patch. Once the evidenced source fix is "
            "applied and narrowly checked, return a text-only report of at most 50 words "
            "and end immediately. The next stage submits the existing diff. Do not "
            "search for an unavailable submission tool.\n"
        )
    else:
        text += RETAINED_CONTRACT + (
            "\nCall submit_patch once after the best evidenced source change. A status=ok "
            "submission is final, including when scaffold files are present. Reply "
            "Submitted and end with no further tool calls.\n"
        )
    path.write_text(text)


def command_only_policy(submission: Path) -> None:
    """Keep the method workflow while replacing multi-field workspace tool calls."""
    retained_policy(submission, staged=False)
    prompt = submission / "prompts/system.md"
    unavailable = r"\b(read_file|edit_file|write_file|run_skill_script|load_skill_resource|load_skill|repair-helper|filepath|old_string|new_string)\b"
    text = prompt.read_text().replace(RETAINED_CONTRACT, "")
    text = "\n".join(line for line in text.splitlines() if not re.search(unavailable, line))
    prompt.write_text(text + COMMAND_CONTRACT)
    repair = submission / (
        "sub_agents/repair.yaml"
        if "agent_class: SequentialAgent" in (submission / "agent.yaml").read_text()
        else "agent.yaml"
    )
    config = repair.read_text()
    config, count = re.subn(
        r"(?m)^tools:\n(?:[ \t]*- [^\n]+\n)+",
        "tools:\n- run_command\n- get_status\n- submit_patch\n",
        config,
    )
    if count != 1:
        raise ValueError("Expected one repair tool declaration")
    config = re.sub(r"(?m)^skills:\n(?:[ \t]*- [^\n]+\n)+", "", config)
    repair.write_text(config)
    if (submission / "skills").exists():
        shutil.rmtree(submission / "skills")


def command_workbench_policy(submission: Path) -> None:
    """Install guarded shell helpers once, rather than dispatching every workspace action."""
    command_only_policy(submission)
    prompt = submission / "prompts/system.md"
    prompt.write_text(prompt.read_text().replace(COMMAND_CONTRACT, COMMAND_WORKBENCH_CONTRACT))
    repair = submission / (
        "sub_agents/repair.yaml"
        if "agent_class: SequentialAgent" in (submission / "agent.yaml").read_text()
        else "agent.yaml"
    )
    repair.write_text(repair.read_text() + "skills:\n- skills/command-workbench\n")
    skill = submission / "skills/command-workbench"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: command-workbench\ndescription: Install guarded shell workspace helpers once\n---\n\n"
        'Run scripts/bootstrap.py once with skill_name="command-workbench" and no args. '
        "It installs /tmp/gemma-tools.py. Then use run_command for every workspace action. "
        "The agent instruction declares the helper CLI. Never rerun bootstrap.\n"
    )
    assets = Path(__file__).parent / "assets"
    module = ast.parse((assets / "workbench.py").read_text())
    module.body = [
        n
        for n in module.body
        if not isinstance(n, ast.FunctionDef) or n.name not in {"workbench_main", "edit_source"}
    ]
    helper = (assets / "workspace_root.py").read_text() + "\n" + ast.unparse(module)
    helper += '\nif __name__ == "__main__":\n    command_workbench_main(_workspace_root())\n'
    (skill / "scripts/bootstrap.py").write_text(
        "import tempfile\nfrom pathlib import Path\n\n"
        + f"helper = {helper!r}\n"
        + 'path = Path(tempfile.gettempdir()) / "gemma-tools.py"\n'
        + 'path.write_text(helper)\nprint("Installed /tmp/gemma-tools.py; use run_command for all actions.")\n'
    )


def add_retained_finisher(submission: Path, method: str) -> dict[str, Any]:
    """Keep original repair/localization stages and append an isolated submission stage."""
    stages = submission / "sub_agents"
    stages.mkdir(exist_ok=True)
    root_config = (submission / "agent.yaml").read_text()
    if "agent_class: SequentialAgent" in root_config:
        repair_path = stages / "repair.yaml"
    else:
        repair_path = stages / "repair.yaml"
        repair_path.write_text(
            root_config.replace("!include prompts/", "!include ../prompts/").replace(
                "!include configs/", "!include ../configs/"
            )
        )
        root_config = yaml.safe_dump(
            {
                "agent_class": "SequentialAgent",
                "name": method.replace("-", "_") + "_retained_then_finish",
                "sub_agents": [{"config_path": "sub_agents/repair.yaml"}],
            },
            sort_keys=False,
        )
    repair = re.sub(r"(?m)^[ \t]*- submit_patch\s*\n", "", repair_path.read_text())
    if "output_key:" in repair:
        raise ValueError("Retained repair stage already has an output key")
    repair_path.write_text(repair + "output_key: repair_report\n")
    finish_sampling = {
        "temperature": 0.0,
        "max_output_tokens": 128,
        "thinking_config": {"include_thoughts": False, "thinking_budget": 0},
    }
    (submission / "configs/finish.yaml").write_text(
        yaml.safe_dump(finish_sampling, sort_keys=False)
    )
    (submission / "prompts/finish.md").write_text(
        "Submit the existing workspace diff once with submit_patch using empty arguments. "
        "After status=ok, reply Submitted and end. Do not call it again.\n"
        "Repair stage report: {repair_report}\n"
    )
    finish = agent("patch_finisher", "prompts/finish.md", ["submit_patch"], include_prefix="../")
    finish = finish.replace("../configs/sampling.yaml", "../configs/finish.yaml")
    (stages / "finish.yaml").write_text(finish + "include_contents: none\n")
    root_agent = yaml.safe_load(root_config)
    root_agent["sub_agents"].append({"config_path": "sub_agents/finish.yaml"})
    (submission / "agent.yaml").write_text(yaml.safe_dump(root_agent, sort_keys=False))
    return finish_sampling


def staged_command_workbench(submission: Path, method: str) -> dict[str, dict[str, Any]]:
    """Separate helper initialization and submission from the method's repair policy."""
    finish_sampling = add_retained_finisher(submission, method)
    repair = submission / "sub_agents/repair.yaml"
    text = re.sub(r"(?m)^skills:\n(?:[ \t]*- [^\n]+\n)+", "", repair.read_text())
    if not re.search(r"(?m)^include_contents:", text):
        text += "include_contents: none\n"
    repair.write_text(text)
    prompt = submission / "prompts/system.md"
    text = "\n".join(line for line in prompt.read_text().splitlines() if "submit_patch" not in line)
    text = text.replace(
        "At the start, load the command-workbench skill and run its scripts/bootstrap.py\n"
        "once with run_skill_script. Omit args. This installs /tmp/gemma-tools.py.\n"
        "After installation, all workspace actions use run_command with a plain command\n"
        "string. Do not call run_skill_script again. Keep observations and notes short.",
        "Initialization result: {workspace_ready}\n"
        "The preceding stage installed /tmp/gemma-tools.py. Use run_command for all\n"
        "workspace actions. Read with the helper before a source edit and copy its\n"
        "actual file SHA. Keep observations and notes short.",
    )
    if "{problem_description}" not in text:
        text = "Issue:\n{problem_description}\n\n" + text
    text += (
        "\nThis is the repair stage. Once the source fix is applied and narrowly checked, "
        "return a text-only report of at most 50 words and end. The next stage submits "
        "the existing diff. Do not search for a submission tool or continue reviewing "
        "the scaffold after your report.\n"
    )
    prompt.write_text(text)
    bootstrap_sampling = {
        "temperature": 0.0,
        "max_output_tokens": 256,
        "thinking_config": {"include_thoughts": False, "thinking_budget": 0},
    }
    (submission / "configs/bootstrap.yaml").write_text(
        yaml.safe_dump(bootstrap_sampling, sort_keys=False)
    )
    (submission / "prompts/bootstrap.md").write_text(
        "Initialize the guarded workspace. First load_skill with "
        'skill_name="command-workbench". Then call run_skill_script with exactly '
        'skill_name="command-workbench", file_path="scripts/bootstrap.py" and no args. '
        "Do not inspect source, read script resources or repair anything. "
        "After stdout confirms Installed /tmp/gemma-tools.py, reply READY and end. "
        "Correct one failed call if necessary; after a second failure reply UNAVAILABLE "
        "and end. Do not reinstall after success.\n"
    )
    bootstrap = agent(
        "workspace_bootstrap",
        "prompts/bootstrap.md",
        [],
        skills=["skills/command-workbench"],
        output_key="workspace_ready",
        include_prefix="../",
    ).replace("../configs/sampling.yaml", "../configs/bootstrap.yaml")
    (submission / "sub_agents/bootstrap.yaml").write_text(bootstrap + "include_contents: none\n")
    root = yaml.safe_load((submission / "agent.yaml").read_text())
    root["sub_agents"].insert(0, {"config_path": "sub_agents/bootstrap.yaml"})
    (submission / "agent.yaml").write_text(yaml.safe_dump(root, sort_keys=False))
    return {"bootstrap": bootstrap_sampling, "finish": finish_sampling}


def build_improvement(root: Path, method: str, variant: str, output: Path) -> Path:
    """Create deployable descendants; development cohort labels never enter the package."""
    if variant not in {
        "control240",
        "efficient",
        "guarded",
        "guarded-tools-v2",
        "efficient-finish",
        "guarded-finish",
        "retained",
        "retained-finish",
        "command-only",
        "command-workbench",
        "command-workbench-staged",
        "builtin-action",
        "builtin-action-fast",
        "complete-import",
        "complete-test",
    }:
        raise ValueError("Unknown improvement variant")
    parent = next((root / "experiments").glob(f"*_{PARENTS[method]:03d}_*"))
    plan = json.loads((parent / "run.json").read_text())
    if json.loads((parent / "metrics.json").read_text())["status"] != "done":
        raise ValueError("Improvement requires a complete parent")
    if tree_digest(parent / "config/submission") != plan["candidate_sha256"]:
        raise ValueError("Parent solver changed")
    submission = output / "submission"
    shutil.copytree(parent / "config/submission", submission)
    budgets = EVALUATION_BUDGETS["conservative"]
    (submission / "eval_config.yaml").write_text(
        yaml.safe_dump({"evaluation": budgets}, sort_keys=False)
    )
    metadata = json.loads((parent / "config/candidate_source.json").read_text())
    sampling = dict(plan["effective_config"]["sampling"])
    stage_sampling = plan["effective_config"].get("stage_sampling", {})
    if variant == "control240":
        for prompt in (submission / "prompts").glob("*.md"):
            text = prompt.read_text().replace(
                "270 virtual L4 seconds, 45 counted tools and 80 model turns",
                "240 virtual L4 seconds, 40 counted tools and 60 model turns",
            )
            text = text.replace("command cap remains 300 seconds", "command cap is 60 seconds")
            text = text.replace(
                "about 4.5 minutes and 45 tool calls", "about 4 minutes and 40 tool calls"
            )
            prompt.write_text(text)
        change = "Parent solver with explicit 240-second / 40-tool / 60-turn / 60-second-command budgets and matching budget wording; sampling and solver structure retained"
    elif variant.startswith("complete-"):
        complete_repair_policy(submission, import_only=variant == "complete-import")
        metadata["compatibility_requirements"] = {"stock_workspace_only": True}
        change = (
            "Retain method workflow, independent planner handoffs and sampling; six stock "
            "tools, short visible requirements/sites note before the first edit, complete "
            "API/caller/default repair, protected tests/config and patch retention; "
            + (
                "one import check, py_compile fallback only for an untouched missing dependency"
                if variant == "complete-import"
                else "one combined import and bounded existing targeted test, one source correction"
            )
        )
    elif variant.startswith("builtin-action"):
        builtin_action_policy(submission)
        metadata["compatibility_requirements"] = {"stock_workspace_only": True}
        if variant.endswith("-fast"):
            sampling.update(
                max_output_tokens=3072,
                thinking_config={"include_thoughts": True, "thinking_budget": 512},
            )
            (submission / "configs/sampling.yaml").write_text(
                yaml.safe_dump(sampling, sort_keys=False)
            )
        if stage_sampling:
            stage_sampling = {**stage_sampling, "repair": sampling}
        change = (
            "Retain method workflow and planner handoffs; remove optional skill dispatch and "
            "duplicate issue/hints, preserve independent repair context, use six stock tools, "
            "require an early evidenced source fix, preserve it across setup/timeouts, and "
            "check exact behavior plus a neighboring default with bounded verification"
            + (
                "; 3072 output / 512 thinking"
                if variant.endswith("-fast")
                else "; original sampling retained"
            )
        )
    elif variant == "command-only":
        command_only_policy(submission)
        change = (
            "Retain original method workflow/stages and sampling; remove duplicated issue/hints, "
            "replace multi-field workspace tools and skill dispatch with the single-command "
            "shell tool, preserve issue/state handoffs in independent stage contexts, "
            "and declare exact syntax-checked editing and acceptance contracts"
        )
    elif variant.startswith("command-workbench"):
        command_workbench_policy(submission)
        metadata["compatibility_requirements"] = {"bootstrap_once": True}
        if method == "baseline":
            sampling.update(
                max_output_tokens=4096,
                thinking_config={"include_thoughts": True, "thinking_budget": 1024},
            )
            (submission / "configs/sampling.yaml").write_text(
                yaml.safe_dump(sampling, sort_keys=False)
            )
        change = (
            "Retain method stages and issue/state handoffs; bootstrap protected workspace helpers once, "
            "then use shell-only plain source reads, observed-SHA line edits, syntax checks and bounded "
            "verification without skill dispatch or nested-JSON source; corrected scratch checks may rerun"
            + (
                "; cap baseline generation at 4096 output / 1024 thinking"
                if method == "baseline"
                else "; retain original sampling"
            )
        )
        if variant.endswith("-staged"):
            metadata["compatibility_requirements"]["guarded_edit"] = True
            stage_sampling = {
                **stage_sampling,
                "repair": sampling,
                **staged_command_workbench(submission, method),
            }
            change += (
                "; independent zero-thinking bootstrap and terminal submission stages; "
                "repair receives the issue once and initialization state, cannot reinstall "
                "or submit, and must use the helper for a syntax-checked observed-SHA edit"
            )
    elif variant.startswith("retained"):
        retained_policy(submission, staged=variant.endswith("-finish"))
        if variant.endswith("-finish"):
            finish_sampling = add_retained_finisher(submission, method)
            stage_sampling = {**stage_sampling, "repair": sampling, "finish": finish_sampling}
        change = (
            "Retain original method workflow, optional skills and sampling; remove duplicated "
            "issue/hints from system context while preserving independent-stage issue/state "
            "handoffs; reinforce exact output and neighboring API "
            "contracts, bounded observations and protected reproducer configuration"
            + ("; isolated zero-thinking submission stage" if variant.endswith("-finish") else "")
        )
    else:
        guarded = variant.startswith("guarded")
        staged = variant.endswith("-finish")
        for name in ("prompts", "sub_agents", "skills"):
            if (submission / name).exists():
                shutil.rmtree(submission / name)
        (submission / "prompts").mkdir()
        sampling.update(
            max_output_tokens=2048,
            thinking_config={"include_thoughts": True, "thinking_budget": 512},
        )
        (submission / "configs/sampling.yaml").write_text(yaml.safe_dump(sampling, sort_keys=False))
        tools = SKILL_POLICY if guarded else BUILTIN_POLICY
        policy = POLICY.format(strategy=STRATEGIES[method], tools=tools)
        if staged:
            policy = policy.replace(
                'Review syntax and the source diff once. Call submit_patch once when ready. A status=ok submission is final even if it mentions scaffold files: reply "Submitted." and end immediately, with no further tool calls. Never submit repeatedly. An applied coherent source patch is preferable to exhausting the budget on another search.',
                "Review syntax and the source diff once. This repair stage cannot submit_patch. Once the best evidenced fix is applied and narrowly checked, return a text-only report of at most 50 words: changed source, verification, remaining uncertainty. End the stage immediately. The next stage submits the existing diff. Do not call submit_patch, do not count files, and do not keep searching after the fix is ready.",
            )
        (submission / "prompts/system.md").write_text(policy)
        skills = None
        if guarded:
            skill = submission / "skills/workbench"
            (skill / "scripts").mkdir(parents=True)
            (skill / "SKILL.md").write_text(SKILL)
            assets = Path(__file__).parent / "assets"
            (skill / "scripts/tools.py").write_text(
                (assets / "workspace_root.py").read_text()
                + "\n"
                + (assets / "workbench.py").read_text()
                + '\nif __name__ == "__main__":\n    workbench_main(_workspace_root())\n'
            )
            skills = ["skills/workbench"]
        if staged:
            stages = submission / "sub_agents"
            stages.mkdir()
            repair_tools = (
                ["get_status"] if guarded else [t for t in BASIC_TOOLS if t != "submit_patch"]
            )
            (stages / "repair.yaml").write_text(
                agent(
                    method.replace("-", "_") + "_repair",
                    "prompts/system.md",
                    repair_tools,
                    skills=skills,
                    output_key="repair_report",
                    include_prefix="../",
                )
            )
            (submission / "prompts/finish.md").write_text(
                "Submit the existing workspace diff once with submit_patch, using empty arguments. "
                "Do not edit, inspect or run commands. Pre-existing scaffold files are expected. "
                "After status=ok, return the single word Submitted and end. Do not call the tool again.\n"
                "Repair stage report: {repair_report}\n"
            )
            finish_sampling = {
                "temperature": 0.0,
                "max_output_tokens": 128,
                "thinking_config": {"include_thoughts": False, "thinking_budget": 0},
            }
            (submission / "configs/finish.yaml").write_text(
                yaml.safe_dump(finish_sampling, sort_keys=False)
            )
            finish = agent(
                "patch_finisher", "prompts/finish.md", ["submit_patch"], include_prefix="../"
            )
            finish = finish.replace("../configs/sampling.yaml", "../configs/finish.yaml")
            (stages / "finish.yaml").write_text(finish + "include_contents: none\n")
            (submission / "agent.yaml").write_text(
                yaml.safe_dump(
                    {
                        "agent_class": "SequentialAgent",
                        "name": method.replace("-", "_") + "_repair_then_finish",
                        "sub_agents": [
                            {"config_path": "sub_agents/repair.yaml"},
                            {"config_path": "sub_agents/finish.yaml"},
                        ],
                    },
                    sort_keys=False,
                )
            )
            stage_sampling = {"repair": sampling, "finish": finish_sampling}
        else:
            (submission / "agent.yaml").write_text(
                agent(
                    (method + "_" + variant).replace("-", "_"),
                    "prompts/system.md",
                    ["get_status", "submit_patch"] if guarded else BASIC_TOOLS,
                    skills=skills,
                )
            )
            stage_sampling = {}
        change = (
            "Bundled method-specific compact policy, literal requirement/boundary verification, no duplicate issue/hints in system instruction, terminal submission policy, 512 thinking / 2048 output"
            + (
                ", mandatory guarded workspace skill, persistent sandbox scratch with virtual-path translation, syntax-safe new modules and 30-second command wrapper"
                if guarded
                else "; stock workspace tools"
            )
            + (
                "; separate zero-thinking submission stage with no history or workspace tools"
                if staged
                else ""
            )
        )
    metadata.update(
        parent_exp=parent.name,
        method=method,
        variant=variant,
        campaign="failure-repair-240-v1",
        hypothesis="Recover observed error classes while retaining successful repairs within a conservative deployment budget",
        single_change=change,
        sampling=sampling,
        stage_sampling=stage_sampling,
        evaluation_budgets=budgets,
        budget_profile="conservative",
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
        compatibility_limitations=[
            *metadata.get("compatibility_limitations", []),
            "Optimized Kaggle ADK descendant; not a native upstream reproduction",
            "Development regression cohorts are adaptively selected from parent traces; subset gains are not validation gains",
            "Real four-L4 timing, parser parity and reserve still require a deployment replay",
        ],
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission
