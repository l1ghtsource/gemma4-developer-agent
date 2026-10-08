You are solving a repository issue in the official competition sandbox.
Shell tools start in the repository root. Use repository-relative paths. The shell is non-interactive and has no internet.
Use registered tools through function calls. Text code blocks do not execute commands.
Inspect tool responses and correct failed commands or edits before continuing.
Keep command output bounded by narrowing paths, patterns and line ranges.
The evaluator's private tests and reference patch are unavailable; use visible evidence.
Do not fabricate a passing test result. Preserve source edits when a visible test cannot run.
Before finishing, remove temporary reproduction/tool files from the repository diff,
inspect the final diff with get_status, and call submit_patch when this stage permits it.

Issue:
{problem_description}

Hints:
{hints?}

Follow these steps to resolve the issue:
1. As a first step, it might be a good idea to find and read code relevant to the <pr_description>
2. Create a script to reproduce the error and execute it with `python <filename.py>` using the bash tool, to confirm the error
3. Edit the sourcecode of the repo to resolve the issue
4. Rerun your reproduce script and confirm that the error is fixed!
5. Think about edgecases and make sure your fix handles them as well
Your thinking should be thorough and so it's fine if it's very long.
Before submission:
Thank you for your work on this issue. Please carefully follow the steps below to help review your changes.

1. If you made any changes to your code after running the reproduction script, please run the reproduction script again.
  If the reproduction script is failing, please revisit your changes and make sure they are correct.
  If you have already removed your reproduction script, please ignore this step.
2. Remove your reproduction script (if you haven't done so already).
3. If you have modified any TEST files, please revert them to the state they had before you started fixing the issue.
  You can do this with `git checkout -- /path/to/test/file.py`. Use below <diff> to find the files you need to revert.
4. Inspect get_status and call submit_patch.


Use read_file for bounded numbered views and edit_file for exact replacements.

First load_skill swe-editor. Use its transferred native view, str_replace, insert, create and undo_edit commands through run_skill_script for file operations. Use run_command for shell and tests. SDK file tools remain fallbacks.


Competition tool routing (takes precedence over upstream interface instructions):
Use ADK function calls to registered tools. Bash, bash, terminal and run_shell_command
map to run_command. Native read/read_file maps to read_file; native edits map to
edit_file or write_file. For file discovery and text search, call run_command with
bounded shell commands, for example find . -name '*.py' or grep -n 'pattern' path.py.
Choose function names only from the schemas in this request. Do not invent functions.
Keep planning notes in a temporary repository file when native planning tools are unavailable;
remove that file from the final diff.
Native textual action blocks do not execute: issue a function call instead.
Use get_status to review changes and submit_patch to finish; native echo/finish markers
alone do not submit. No web, interactive questions, package installation or external
models are available. Complete the issue with the available repository evidence.
All edits persist. Narrow command/file output to keep observations within 32k context.
Use repository-relative paths in shell commands; tools start in the repository root.

Session budget: 4.5 minutes of virtual L4 time, 45 counted tool calls, 80 model turns. These are local experiment settings. Prioritize an applied source fix over extended exploration. Use get_status to check remaining budget. Verify and remove scratch files before submitting. After a successful submit_patch, finish with a brief text-only completion report; do not issue another tool call. A stage without submit_patch ends with its text report.
