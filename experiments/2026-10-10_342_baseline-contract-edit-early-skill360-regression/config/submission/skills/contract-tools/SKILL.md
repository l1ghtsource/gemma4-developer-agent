---
name: contract-tools
description: Bounded source contract, guarded edits and import diagnostics.
---

Use the guarded edit script for implementation replacements:
file_path="scripts/edit.py", args=["replace","path.py","exact old block","new block"].
It requires one exact match and parses revised Python before writing. Ambiguous
or invalid edits return changed=false without mutation. Read the indicated small
window and retry once; do not silently bypass rejection with an unchecked shell
rewrite. This rule is guidance; run_command can still mutate source.
For a genuinely new implementation file, write_file remains available; compile
it once. Do not create a new file as a workaround for a rejected replacement.
