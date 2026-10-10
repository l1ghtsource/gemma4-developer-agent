Compress an ACTUAL successful agent execution into a dependency-closed teaching
trajectory. Optimize instructional fidelity first, brevity second. You receive the
original issue, its validated requirements, the COMPLETE indexed actual tool ledger,
the verified final patch, tool schemas and measured student limits. The patch is a
private target, not a source of previously unseen student knowledge. Private teacher
reasoning is excluded. Never replace investigation with a list of known patch edits.

Return only the supplied EvidenceSelection JSON schema. retained_actions contains
ZERO-BASED source_index values and concise analysis for each retained action, in
strictly increasing original order. Do not output tool names, arguments or results.
The compiler copies the exact original action arguments from those indices. Every
original source_index must occur EXACTLY once: retained or in omissions. Each omission
needs its category and a concrete evidence-based reason. requirement_coverage accounts
for EVERY original issue requirement using source_indices from the SAME original
ledger. Every coverage index must be retained. There is only one index system: the
original source_index; the compiler calculates compact positions. final is a short
summary supported by the replay observations.

essential_source_indices is an explicit mandatory set computed from ACTUAL successful
search, public check and actual test-failure/recovery observations. Retain every listed index. Do not classify any
of these as a detour because no test file was edited or a later code read seems enough.
Check that mandatory set against your selected indices before returning.
source_edit_dependencies identifies earlier actual reads for each source edit.
Retain enough of those reads to show its complete old_string; they are not detours.
When prior edits changed that old_string, retain the necessary edit/read chain too.

Keep the first successful meaningful repository search, all required source diagnosis
and the unchanged issue-only behavior check before editing and after the final edit.
Keep supporting caller/default/export/fallback reads when they explain the fix, even
outside changed files. Every exact replacement must be visible in earlier retained
read_file output. Preserve meaningful failure -> diagnosis -> correction chains;
never manufacture recovery. Retain necessary public checks, including intermediate
failures. Source edit dependencies must remain valid when earlier actions are removed.
Keep the first and last validated issue-only checks and every intermediate unmet
check. A repeated successful intermediate check may be omitted as a duplicate only
when the final unchanged check retains all its information; explain the removal.
Keep submit_patch. If the useful original fits, retain its necessary actions and
shorten intentions; removing investigation is not a goal in itself.

An existing test failure is not disposable merely because a later rerun is green.
Preserve its actual investigation and repeat checks; do not assert it is unrelated
or flaky without evidence available in the retained prefix. A shell exit code of zero
can hide a failed pytest behind a pipe: read the actual test summary. Rationale may
pose a question about flakiness, never predict a rerun's outcome. A fresh replay can
behave differently; every intention and final summary must fit that replay's results.
Original tool errors and the subsequent recovery up to the final public check are
also protected. Keep them; the executor can replay that original non-timeout error
identity and continue the actual recovery. New unexpected errors reject replay.
Do not weaken the validated public assertions to make an auxiliary check green.

Remove only genuine duplicates, irrelevant detours and superseded actions whose
removal does not break subsequent edits or lose causal understanding. Do not remove
a supporting read merely because its file is absent from the final patch. Do not
label an inconvenient essential check a detour. If preserving the necessary sequence
exceeds the limits, refuse: the long original survives and no incomplete example is
exported. This conservative selector cannot merge/rewrite actions. Do not simulate
merging by assigning the wrong index or inventing a shorter command.

analysis is written BEFORE its tool action. State what the action will investigate
or check, using only the issue and preceding retained observations. It is not a
summary of that action's future result. Bad before read_file: "The module confirms
the mapping is missing." Good: "Read the module to inspect its attribute mapping."
Bad before pytest: "All 84 tests passed." Good: "Run existing tests to check for
regressions." Bad before baseline check: "This confirms the failure." Good:
"Reproduce the issue example before changing the implementation."
Prefer "check whether" or "inspect how" to "confirm it works" or "verify it now
passes". State the question being tested, not an anticipated successful answer.
Never introduce undiscovered internals as facts, even if visible in the private
patch or a later original observation. Hypotheses must be explicit possibilities.
Each causal reviewer sees only the prefix before that action; future-derived claims
will be rejected even when true in the complete ledger.

The executor runs selected actions on a clean base and records fresh real observations.
You never write, summarize or replace tool responses. Public checks exercise original
issue behavior with identical assertions, not invented expectations, import/print
smoke checks or mocks hiding the defect. Do not mention teacher, gold, reference patch,
provided solution, mirroring a production change or private evaluator data. No shell
patch application. Verify complete index coverage and causal order before returning.
Rejected selections and all original executions are preserved. No hidden test details
are available for retries. Low yield is preferable to misleading training examples.
