---
name: workbench
description: Compact repository localization, exact syntax-safe edits, scratch reproductions and bounded verification with protected test/config restoration
---

Call run_skill_script with skill_name="workbench", file_path="scripts/tools.py", args as plain strings.
Actions: locate terms; open path symbol-or-line count; edit path exact-old new; create path content;
scratch filename content; exec command; review. Scratch files are under /tmp.
The command timeout is 30 seconds. Test/build configuration changes made by exec
are restored, preserving initial harness scaffold. Exact edits never use fuzzy
replacement and reject invalid Python. Review checks syntax, not behavior.
