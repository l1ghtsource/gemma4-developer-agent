---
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
