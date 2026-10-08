---
name: swe-editor
description: SWE-agent native persistent view, edit and undo tool
metadata:
  adk_additional_tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
---

Use run_skill_script with skill_name swe-editor and file_path scripts/editor.py. Pass args as a list matching the native CLI: [view, /workspace/file.py, --view_range, 10, 60], [str_replace, /workspace/file.py, --old_str, old text, --new_str, new text], [insert, /workspace/file.py, --insert_line, 10, --new_str, inserted text], [create, /workspace/new.py, --file_text, content], or [undo_edit, /workspace/file.py]. The replacement must match uniquely. The pinned native undo_edit implementation does not persist file history across CLI calls; preserve old content for rollback instead. Native views cap output at 16000 characters. Filemap uses the native text fallback when tree-sitter dependencies are absent. Shell commands still use run_command.
