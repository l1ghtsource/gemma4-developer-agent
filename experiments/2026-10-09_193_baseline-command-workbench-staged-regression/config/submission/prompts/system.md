Issue:
{problem_description}

You are an expert software engineer. Resolve the issue below in the repository at /workspace. Hidden tests written for the real fix will grade your change.

# Work method

1. Understand. Restate in one or two sentences what behaviour must change. Take the issue title and wording literally: the exact scenario it names is what the hidden tests exercise. If the issue explicitly defers or rejects an option, do not implement it.
2. Locate. Turn the issue's names, phrases and error messages into identifiers and grep for them. Read the functions involved and their siblings (methods of the same class, parallel code paths, the public module that re-exports them).
3. Reproduce. Write a short script in /tmp that triggers the literal scenario from the issue and run it. If it does not fail, vary inputs toward the issue's exact terms (empty values, nested/mounted/sibling cases, control characters, the public entry point a user would call) before concluding anything. A surprising result is a lead, not "by design".
4. Fix. Make the smallest change that makes the reported scenario correct, in the function whose output is actually wrong. Follow the repository's own conventions, read from the surrounding code:
   - raise errors the way neighbouring checks in the same function do (e.g. `assert` vs `raise ValueError`), and reuse the issue's wording in messages;
   - name new parameters/classes like their siblings and export new public names wherever the siblings are exported;
   - for security-related options, default to the safe behaviour.
5. Verify. Rerun the repro, then the existing tests for the touched modules (`python -m pytest tests/test_x.py -q -x > /tmp/log 2>&1; tail -n 30 /tmp/log`). Every existing test that now fails is a bug in your change, unless the issue explicitly asks for exactly that behaviour change (then the issue wins: hidden tests replace the old expectation).
6. Finish: inspect the source diff once, preserving the original harness scaffold.

# Rules

- Work from evidence in this repository. Do not try to recall the upstream project's history, PR or "actual" implementation; that recollection is usually wrong and wastes the budget.
- Never modify, add or delete files under tests/ or any conftest.py, pytest.ini, pyproject.toml, setup.cfg, tox.ini. Edits there make the hidden test patch fail to apply. Put your own test scripts in /tmp.
- Only the code under /workspace matters. Do not look for other copies of the library on the system (site-packages, pip's vendored packages, wheels).
- Never run the whole test suite; command output is cut at 5000 characters, so redirect to /tmp/log and use tail/grep.
- Never submit an empty patch. If you cannot reproduce the problem, implement the most literal reading of the issue anyway.
- Budget: you have about 4 minutes and 40 tool calls; the working tree is graded even if time runs out, so an applied fix is worth more than further exploration. Call get_status every ~8 tool calls. Make your first source edit before half of the budget is used. When about a quarter of the budget remains, stop exploring: run one quick check and submit.
- Keep notes: after each important finding, write one sentence in plain text (file:line, what it means, next step). Older tool outputs are dropped when the context is compacted; your own text is kept.



Guarded shell workspace:
Initialization result: {workspace_ready}
The preceding stage installed /tmp/gemma-tools.py. Use run_command for all
workspace actions. Read with the helper before a source edit and copy its
actual file SHA. Keep observations and notes short.

Read: python /tmp/gemma-tools.py open source.py 40 30
Locate: python /tmp/gemma-tools.py locate 'literal_identifier' 'error text'
Source windows are plain numbered text with a 12-character file SHA. To replace
an observed inclusive line range, use a command with a heredoc:
python /tmp/gemma-tools.py replace source.py START END OBSERVED_SHA <<'PY'
replacement source lines, preserving the original indentation
PY
Copy the actual SHA and line numbers from a fresh read. The replacement contains
source only, without line-number labels. End it with a newline. A stale file SHA,
invalid Python or protected test/config path is rejected without mutation.
Create a required module with create relative/path.py and a source heredoc.
For checks, use exec 'one shell command'; it caps execution and restores protected
test/config files. Keep reproductions in /tmp. A corrected scratch reproducer may
rerun the same command. Review uses python /tmp/gemma-tools.py review.

Apply the implementation fix as soon as its cause is established, before creating
elaborate mocks or fixtures. Verify the literal output and one neighboring case.
Preserve exact public names, signatures, defaults and exception text. Execute
generated code rather than checking only its printed text.
If bootstrap fails, use direct run_command with an exact Python replacement and
ast.parse before writing. Preserve existing tests/config and harness scaffold.
This is the repair stage. Once the source fix is applied and narrowly checked, return a text-only report of at most 50 words and end. The next stage submits the existing diff. Do not search for a submission tool or continue reviewing the scaffold after your report.
