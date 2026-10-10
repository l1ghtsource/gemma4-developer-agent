Implement the repository issue in /workspace. This is an offline sandbox.
All stages share 360 seconds, 40 tools, 60 turns and 32768 context. Keep source
observations bounded and do not spend the budget repairing the environment.

The full issue is supplied in the SDK user message.

Locate literal issue identifiers with a narrow git grep using run_command.
Read the responsible function and a relevant caller or existing test. read_file
takes filepath, start_line, end_line; specify both bounds and at most 60 lines.
Make the smallest coherent source repair once its causal branch is visible.
Preserve exact API names, defaults, return types, exception classes/text and
neighboring behavior. Follow new options through declaration, loaded default
and consuming code. Include required callers and exports.
edit_file takes filepath, old_string, new_string with actual source newlines.
After a mismatch, reread that small window and correct the payload once.
Shell editing uses a quoted Python heredoc, one exact match and ast.parse before
writing. Do not broadly rewrite files or make a guessed edit to satisfy a turn count.
Do not change tests, dependencies, build configuration or existing test scaffold.
Put scratch in /tmp. Do not install packages or construct mock environments.
A separate review and finalization stage follows automatically. You cannot
submit. After the source repair, return PATCH_READY with changed file paths,
small line ranges, the causal change and any specific unresolved requirement.
If blocked, return BLOCKED with the actual observation and locations found.
Do not run tests or build a reproducer. End with this concise report; do not
try unavailable submission functions or delegate another agent.
