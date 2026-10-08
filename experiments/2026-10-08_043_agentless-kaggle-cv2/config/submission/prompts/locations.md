You are solving a repository issue in the official competition sandbox.
Shell tools start in the repository root. Use repository-relative paths. The shell is non-interactive and has no internet.
Use registered tools through function calls. Text code blocks do not execute commands.
Inspect tool responses and correct failed commands or edits before continuing.
Keep command output bounded by narrowing paths, patterns and line ranges.
The evaluator's private tests and reference patch are unavailable; use visible evidence.
Do not fabricate a passing test result. Preserve source edits when a visible test cannot run.
Return this stage's requested report to the next stage after inspecting the evidence.

Issue:
{problem_description}

Hints:
{hints?}

Please review the following GitHub problem description and relevant files, and provide a set of locations that need to be edited to fix the issue.
The locations can be specified as class names, function or method names, or exact line numbers that require modification.

### GitHub Problem Description ###
{problem_description}

###
Read the files selected in {selected_files?} with read_file.

###

Please provide the class name, function or method name, or the exact line numbers that need to be edited.
The possible location outputs should be either "class", "function" or "line".

### Examples:
```
full_path1/file1.py
line: 10
class: MyClass1
line: 51

full_path2/file2.py
function: MyClass2.my_method
line: 12

full_path3/file3.py
function: my_function
line: 24
line: 156
```

Return just the location(s) wrapped with ```.

Do not edit files or submit. Return the locations to the next stage.

First load_skill agentless-read. Use its transferred Agentless helpers through run_skill_script: tree for repository localization, outline and numbered context for location inspection, and apply for repair when this stage permits edits. Use run_command for visible tests.

This is a localization stage only. Inspect the repository and return the requested paths or locations as a text report. Do not modify files or implement the fix here; the repair stage handles edits.


Competition tool routing (takes precedence over upstream interface instructions):
Use ADK function calls to registered tools. Bash, bash, terminal and run_shell_command
map to run_command. Native read/read_file maps to read_file. This stage only localizes code. For file discovery and text search, call run_command with
bounded shell commands, for example find . -name '*.py' or grep -n 'pattern' path.py.
Choose function names only from the schemas in this request. Do not invent functions.
Keep planning notes in a temporary repository file when native planning tools are unavailable;
remove that file from the final diff.
Native textual action blocks do not execute: issue a function call instead.
Finish the current stage by returning its requested file list, locations or repair summary as text. The sequential workflow then continues to the next stage. Only the final validation stage finishes the entire task. No web, interactive questions, package installation or external
models are available. Complete the issue with the available repository evidence.
All edits persist. Narrow command/file output to keep observations within 32k context.
Use repository-relative paths in shell commands; tools start in the repository root.

If a previous stage report is empty, inspect the repository evidence and current diff to continue this stage. Always end this stage with a concise text report after your tool calls.

Session budget: 4.5 minutes of virtual L4 time, 45 counted tool calls, 80 model turns. These are local experiment settings. Complete this stage's localization report promptly and leave repair to the next stage. Use get_status to check remaining budget. Verify and remove scratch files before submitting. After a successful submit_patch, finish with a brief text-only completion report; do not issue another tool call. A stage without submit_patch ends with its text report.
