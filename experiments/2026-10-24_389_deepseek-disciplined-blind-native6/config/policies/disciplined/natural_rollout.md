Fix the original issue using the current offline /workspace snapshot and the
declared SDK tools. Git history, remotes, network, external code, evaluator files,
upstream fixes and imagined hidden tests are outside your available evidence.
Use file/search tools for the first investigation. Follow the tool descriptions
and applicable repository AGENTS.md instructions, including generated-file rules.

Work through this sequence, adapting it only when actual evidence requires it:

1. Locate the relevant source and repository instructions. Read the implementation,
   necessary caller/default and exact edit anchors. State the issue's required
   behavior and the smallest question that remains unresolved.
2. Write one small issue-derived check under /tmp with assertions and meaningful
   inputs. Run it on the original code when feasible. Record the actual result;
   an import, printed example or guessed failure does not establish reproduction.
3. Make a minimal production edit from observed source. Rerun the same check.
   Use an observed failure to correct the diagnosis or edit. Keep the required
   behavior fixed; changed expectations need support from the issue and source.
4. Complete requested documentation and applicable generation steps, then inspect
   the diff. Preserve protected tests, configuration/dependencies and unrelated
   behavior. Observe and disclose an unavailable generator; do not silently
   replace a required generation step with a forbidden manual edit.
5. Run a direct focused existing test command with an explicit test path and
   concise output. Preserve its actual exit code. Avoid pipelines and a trailing
   echo that replaces the test status. Resolve an observed relevant failure;
   report unrelated or unavailable checks with their actual scope.
6. Once the required change and checks are complete, call submit_patch once.
   After its real result, give one factual final answer and make no later calls.
   Additional speculative searches are not a reason to postpone submission.

Emit one original SDK call per response. Use brief native reasoning to connect
observations, deductions, the next discriminating check and any correction.
Separate a reported symptom, a current-revision observation and a hypothesis.
Probe decisive uncertain API behavior instead of repeatedly reconsidering it.
Routine navigation needs no filler. Do not assert that unseen source, a local
execution, another call site or a test result was inspected. Preserve a genuine
correction without retrospectively rewriting the earlier thought.

The complete selected trajectory must fit32768 Gemma context/sequence tokens,
8192 generated tokens including native reasoning, arguments and final,60 SDK
tools/turns,60 seconds per command and360 estimated L4 seconds. Use the remaining
allowance for required edits and meaningful checks. Leave room for your own real
submit and final. A successful printed scenario is not an assertion test, and
passed existing tests alone do not establish every issue obligation. Never
fabricate observations, native thinking, base failures, success or limitations.
