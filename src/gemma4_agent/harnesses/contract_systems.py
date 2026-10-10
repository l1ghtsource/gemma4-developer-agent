import json
import shutil
from pathlib import Path

import yaml

from gemma4_agent.harnesses.alpha_candidates import completed_source
from gemma4_agent.harnesses.candidates import BASIC_TOOLS, MODEL, agent
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json

FEATURES = {
    "loop": (),
    "context": ("context",),
    "edit": ("edit",),
    "probe": ("probe",),
    "combined": ("context", "edit", "probe"),
    "callers": ("callers",),
}
POLICY = """Resolve the repository issue in /workspace with a small, complete implementation patch.
The full issue arrives in the user message. Work from literal requirements and
actual repository source. This is offline. All calls, thinking, compaction and
tools share 360 seconds, 40 tools, 60 turns and 32768 context.

Locate the most specific issue identifier with one narrow git grep using
run_command. Prefer observed paths, function names, traceback frames and exact
messages. Use read_file with filepath,start_line,end_line and at most 60 lines.
Read the causal branch and one relevant caller or existing test. Resolve public
defaults, option consumption, exports, return types and exact error contracts
that the issue actually changes. A same-name source match is a hypothesis.
For a new option, find its declaration, loaded default and consuming branch.

{context}
Apply the smallest coherent fix after the relevant branch is visible. Include
necessary callers or exports. Preserve independent options and neighboring
behavior. Do not make a guessed edit merely to meet a turn number. Aim to
finish source work in about 8-12 actions; this is guidance, not another cap.
{edit}
Do not change tests, dependency/build configuration or existing scaffold.
Do not install packages, fabricate modules or construct mock environments.
{verify}
Correct a demonstrated source defect once; keep an evidenced patch when a
check is unavailable. Do not equate an import, a print or a generated check
with the hidden verifier. Check the short source diff when a concrete caller
contract remains unresolved. With less than about 60 seconds left, avoid new
investigations and submit the existing coherent patch. get_status is budget
and submission state, not source or git diff. All limits remain shared.
Call submit_patch. End immediately when status is ok and patch_size is positive;
files_changed describes the filtered implementation patch. An empty patch
allows one source-grounded correction and resubmission. No submission loops.
"""
STOCK_EDIT = """Use edit_file with filepath,old_string,new_string and actual source newlines.
After a mismatch, reread that small window and retry exactly once. Shell edits
must check one exact match and ast.parse revised Python before writing."""
STOCK_VERIFY = """Run one import check bounded to 20 seconds. If an unchanged dependency blocks
it, use py_compile on the changed Python files once. Do not repair setup."""
SKILL_LOAD = """First call load_skill(skill_name="contract-tools"). This packaged skill defines
your source/edit/check operations. Load it before searching or changing source,
then follow the relevant script route below rather than replacing it with shell
reads, writes or checks. Do not reload the skill. Call
run_skill_script with skill_name="contract-tools", file_path as shown below,
and args as an array of plain strings with actual newlines, no extra quoting.
Do not bootstrap or install a helper. These calls consume the shared budget.
"""
CONTEXT_POLICY = """After locating the responsible Python function or class, use the compact
source context once: file_path="scripts/context.py", args=["path.py","qualified.symbol"]
or args=["path.py","line_number"]. The result gives the actual signature/defaults,
async/class qualification, small source windows and bounded possible use sites.
Inspect the most relevant caller/default consumer before editing when the issue
crosses an API boundary. It is lexical source evidence, not a resolved call graph.
Missing/dynamic/aliased callers require one narrow lexical fallback; do not loop.
"""
EDIT_POLICY = """Use the guarded edit script for implementation replacements:
file_path="scripts/edit.py", args=["replace","path.py","exact old block","new block"].
It requires one exact match and parses revised Python before writing. Ambiguous
or invalid edits return changed=false without mutation. Read the indicated small
window and retry once; do not silently bypass rejection with an unchecked shell
rewrite. This rule is guidance; run_command can still mutate source.
For a genuinely new implementation file, write_file remains available; compile
it once. Do not create a new file as a workaround for a rejected replacement.
"""
PROBE_POLICY = """For a directly importable public behavior, perform one short discriminating
check after applying the patch. Use file_path="scripts/probe.py" and
args=["--code","from pkg.module import function\\nassert function(...) == literal_required_value\\nassert function(neighboring_input) == preserved_value"].
Use actual newlines and requirements from the issue or existing public source,
never a guessed expected value. The helper executes the same assertions in two
fresh Python processes with base and current import bytes, at most 10 seconds
each, without swapping the actual workspace patch. It reports whether changed
source was imported and whether a baseline assertion failure becomes success.
Direct filesystem/native/dynamic loading is outside this import substitution.
If patched source reveals a genuine requirement contradiction, correct it once
and rerun the same check once. Missing imports, timeouts, checks that pass both
versions and checks that never import changed source are inconclusive. Preserve
an evidenced patch and use one py_compile fallback. Do not expand the fixture,
create stubs or repair dependencies. If a tiny meaningful assertion is infeasible,
use the ordinary 20-second import/compile route immediately. Never probe twice
merely to manufacture a discriminating check. Generated checks are diagnostics.
"""
CALLERS_POLICY = """If your patch changes or removes a Python module function's arguments/name,
run the read-only caller audit once after that edit:
file_path="scripts/callers.py", args=[]. It compares HEAD/current signatures
with current source calls and explicit imports/aliases. It does not import or
execute repository code. Inspect each reported source location against the
actual issue before correcting an incompatible caller. Make one coherent
caller correction and rerun the audit once only when it reported a mismatch.
Do not change source to satisfy an unsupported static guess. An empty report
is inconclusive, not proof of API compatibility. Methods, decorated functions,
re-exports, dynamic calls, argument unpacking and shadowed names are unresolved.
Do not run this for a body-only fix, and do not build a graph or repair setup.
"""


def build_contract_system(source_run: Path, output: Path, variant: str, *, mode: str) -> Path:
    """Freeze comparable single-loop systems with separately declared tool mechanisms."""
    if mode not in FEATURES:
        raise ValueError("Unknown contract system mode")
    ancestry = completed_source(source_run)
    original = source_run / "config/submission"
    metadata = json.loads((original.parent / "candidate_source.json").read_text())
    budgets = yaml.safe_load((original / "eval_config.yaml").read_text())["evaluation"]
    if (
        ancestry["method"] != "baseline"
        or metadata.get("stage_sampling")
        or (original / "skills").exists()
        or (original / "sub_agents").exists()
        or budgets != EVALUATION_BUDGETS["six-minute"]
    ):
        raise ValueError("Contract system requires a completed root six-minute baseline")
    submission = output / "submission"
    shutil.copytree(original, submission)
    features = FEATURES[mode]
    prefix = SKILL_LOAD if features else ""
    prompt = prefix + POLICY.format(
        context=CONTEXT_POLICY if "context" in features else "",
        edit=EDIT_POLICY if "edit" in features else STOCK_EDIT,
        verify=(
            PROBE_POLICY
            if "probe" in features
            else (CALLERS_POLICY if "callers" in features else "") + STOCK_VERIFY
        ),
    )
    if "context" in features:
        prompt = prompt.replace(
            "Use read_file with filepath,start_line,end_line and at most 60 lines.",
            "Use scripts/context.py for bounded source observations: args=[path,line] "
            "or [path,qualified_symbol]. Direct read_file is unavailable. Inspect a "
            "caller at its returned line with the same script.",
        )
    (submission / "prompts/system.md").write_text(prompt)
    tools = list(BASIC_TOOLS)
    if "context" in features:
        tools.remove("read_file")
    if "edit" in features:
        tools.remove("edit_file")
    (submission / "agent.yaml").write_text(
        agent(
            "contract_solver",
            "prompts/system.md",
            tools,
            skills=["skills/contract-tools"] if features else None,
        )
    )
    # agent() uses the shared fixed model; inherited sampling remains byte-identical.
    assert MODEL in (submission / "agent.yaml").read_text()
    assets = Path(__file__).parent / "assets"
    if features:
        skill = submission / "skills/contract-tools"
        (skill / "scripts").mkdir(parents=True)
        sections = {
            "context": CONTEXT_POLICY,
            "edit": EDIT_POLICY,
            "probe": PROBE_POLICY,
            "callers": CALLERS_POLICY,
        }
        (skill / "SKILL.md").write_text(
            "---\nname: contract-tools\ndescription: Bounded source contract, guarded edits and import diagnostics.\n---\n\n"
            + "\n".join(sections[feature] for feature in features)
        )
        scripts = {
            "context": "contract_context.py",
            "edit": "repair_helper.py",
            "probe": "import_probe.py",
            "callers": "caller_audit.py",
        }
        for feature in features:
            (skill / f"scripts/{feature}.py").write_text(
                (assets / "workspace_root.py").read_text()
                + "\n"
                + (assets / scripts[feature]).read_text()
                + '\nif __name__ == "__main__":\n    main(_workspace_root())\n'
            )
    metadata.update(
        variant=variant,
        parent_exp=source_run.name,
        campaign="contract-systems360-v1",
        reproduction_scope="Custom single-loop Gemma Kaggle system derived from the completed baseline; coherent policy, stock-tool changes and permitted deterministic skills are declared component comparisons, not a native upstream agent reproduction",
        source_references=[ancestry],
        stage_sampling={},
        contract_features=list(features),
        hypothesis="Bounded contract evidence, pre-write guards and discriminating import checks may reduce observed missed callers, malformed edits and self-confirming verification under the same six-minute allocation",
        single_change="Common coherent single-loop policy and six stock tools versus exact baseline; component descendants add only their declared skill/tool/verification mechanism versus the new loop control. Combined candidate bundles all three. Root sampling and common runtime remain unchanged",
        compatibility_requirements={
            "contract_features": list(features),
            "single_stage_issue": True,
        },
        contract_limitations=[
            "Context use sites are bounded lexical candidates, not a complete directed call graph",
            "Probe substitutes normal imports only; generated assertions are not hidden validation",
            "Skill invocation, correction counts and early-finish reserve are guidance",
            "Shell/write tools can bypass guarded edits; audit actual actions",
            "External159 search remains adaptively exposed development; require full317 confirmation",
        ],
        candidate_sha256=tree_digest(submission),
        submission_files=tree_hashes(submission),
    )
    if "callers" in features:
        metadata.update(
            hypothesis="A conditional read-only audit of changed function signatures and bound source calls may prevent incomplete API repairs without adding a separate reasoning stage",
            single_change="Versus the common contract-loop control, add only the permitted caller-audit skill and conditional audit/correction guidance; preserve stock tools, verification, sampling and shared caps",
            contract_limitations=metadata["contract_limitations"]
            + [
                "Caller audit resolves only conservative module-function bindings; no warnings do not prove compatibility",
                "Caller corrections and conditional invocation are model guidance, not automatic source edits",
            ],
        )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission
