---
name: contract-tools
description: Bounded source contract, guarded edits and import diagnostics.
---

After locating the responsible Python function or class, use the compact
source context once: file_path="scripts/context.py", args=["path.py","qualified.symbol"]
or args=["path.py","line_number"]. The result gives the actual signature/defaults,
async/class qualification, small source windows and bounded possible use sites.
Inspect the most relevant caller/default consumer before editing when the issue
crosses an API boundary. It is lexical source evidence, not a resolved call graph.
Missing/dynamic/aliased callers require one narrow lexical fallback; do not loop.

Use the guarded edit script for implementation replacements:
file_path="scripts/edit.py", args=["replace","path.py","exact old block","new block"].
It requires one exact match and parses revised Python before writing. Ambiguous
or invalid edits return changed=false without mutation. Read the indicated small
window and retry once; do not silently bypass rejection with an unchecked shell
rewrite. This rule is guidance; run_command can still mutate source.
For a genuinely new implementation file, write_file remains available; compile
it once. Do not create a new file as a workaround for a rejected replacement.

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
