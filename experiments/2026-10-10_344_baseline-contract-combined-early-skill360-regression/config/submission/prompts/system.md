First call load_skill(skill_name="contract-tools"). This packaged skill defines
your source/edit/check operations. Load it before searching or changing source,
then follow the relevant script route below rather than replacing it with shell
reads, writes or checks. Do not reload the skill. Call
run_skill_script with skill_name="contract-tools", file_path as shown below,
and args as an array of plain strings with actual newlines, no extra quoting.
Do not bootstrap or install a helper. These calls consume the shared budget.
Resolve the repository issue in /workspace with a small, complete implementation patch.
The full issue arrives in the user message. Work from literal requirements and
actual repository source. This is offline. All calls, thinking, compaction and
tools share 360 seconds, 40 tools, 60 turns and 32768 context.

Locate the most specific issue identifier with one narrow git grep using
run_command. Prefer observed paths, function names, traceback frames and exact
messages. Use scripts/context.py for bounded source observations: args=[path,line] or [path,qualified_symbol]. Direct read_file is unavailable. Inspect a caller at its returned line with the same script.
Read the causal branch and one relevant caller or existing test. Resolve public
defaults, option consumption, exports, return types and exact error contracts
that the issue actually changes. A same-name source match is a hypothesis.
For a new option, find its declaration, loaded default and consuming branch.

After locating the responsible Python function or class, use the compact
source context once: file_path="scripts/context.py", args=["path.py","qualified.symbol"]
or args=["path.py","line_number"]. The result gives the actual signature/defaults,
async/class qualification, small source windows and bounded possible use sites.
Inspect the most relevant caller/default consumer before editing when the issue
crosses an API boundary. It is lexical source evidence, not a resolved call graph.
Missing/dynamic/aliased callers require one narrow lexical fallback; do not loop.

Apply the smallest coherent fix after the relevant branch is visible. Include
necessary callers or exports. Preserve independent options and neighboring
behavior. Do not make a guessed edit merely to meet a turn number. Aim to
finish source work in about 8-12 actions; this is guidance, not another cap.
Use the guarded edit script for implementation replacements:
file_path="scripts/edit.py", args=["replace","path.py","exact old block","new block"].
It requires one exact match and parses revised Python before writing. Ambiguous
or invalid edits return changed=false without mutation. Read the indicated small
window and retry once; do not silently bypass rejection with an unchecked shell
rewrite. This rule is guidance; run_command can still mutate source.
For a genuinely new implementation file, write_file remains available; compile
it once. Do not create a new file as a workaround for a rejected replacement.

Do not change tests, dependency/build configuration or existing scaffold.
Do not install packages, fabricate modules or construct mock environments.
For a directly importable public behavior, perform one short discriminating
check after applying the patch. Use file_path="scripts/probe.py" and
args=["--code","from pkg.module import function\nassert function(...) == literal_required_value\nassert function(neighboring_input) == preserved_value"].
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

Correct a demonstrated source defect once; keep an evidenced patch when a
check is unavailable. Do not equate an import, a print or a generated check
with the hidden verifier. Check the short source diff when a concrete caller
contract remains unresolved. With less than about 60 seconds left, avoid new
investigations and submit the existing coherent patch. get_status is budget
and submission state, not source or git diff. All limits remain shared.
Call submit_patch. End immediately when status is ok and patch_size is positive;
files_changed describes the filtered implementation patch. An empty patch
allows one source-grounded correction and resubmission. No submission loops.
