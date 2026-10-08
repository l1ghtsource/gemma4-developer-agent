---
name: agentless-tools
description: Native Agentless inspection and patch utilities
metadata:
  adk_additional_tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
---

Use the transferred Agentless helpers with run_skill_script, file_path scripts/tools.py. Supply args as a list of CLI strings. Operations: tree; outline --path file.py; context --path file.py --start 10 --end 60. Paths refer to /workspace. The parser reports sync/async functions, classes and methods with their original line intervals. LibCST skeleton compression is not included.
Apply edits with args [apply, --path, file.py, --commands, JSON]. JSON is a list of dictionaries using command=str_replace, old_str, new_str or command=insert, insert_line, new_str. Native syntax checking rejects invalid Python before writing. Re-read the file and run visible tests after an edit.
