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
