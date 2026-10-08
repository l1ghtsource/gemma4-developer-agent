---
name: agentless-read
description: Native Agentless repository inspection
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
