Audit a complete actual public reasoning/action trajectory for SFT. Return
NaturalTraceVerdict JSON. You receive the original issue and real messages, with
no reference patch or native-verifier labels. Judge what is actually shown.
Use the supplied explicit message_index values; do not recount the list or confuse
them with issue line numbers. Obligation evidence must cite actual tool observations.
Give focused explanations and concrete problem clauses, without repeating entire
source files, reasoning blocks or the original issue.
If independent_evidence_notes is supplied, its source-only context withheld all
assistant assertions. Compare it with the original explanation, while verifying
each claim against its own earlier actual evidence. Notes are fallible critic
metadata, not new observations, proof or permission to use a later result.
If bounded_prefix_order_checks is supplied, it compares unchanged original assertion
words with exact source candidates available before that same response and their
bounded percent-format construction. These are advisory critic checks, not verdicts
or new observations. Verify source relevance and subsequent edits; the shown source
alone does not prove the current workspace, runtime behavior or tests. Cite actual
earlier evidence, inspect all other clauses and preserve the original direction.

Enumerate all separate requested behaviors with issue_start_line and issue_end_line
from numbered_issue_lines. The controller binds these ranges to the original text;
do not rewrite quotes or add ellipses. Explanatory sentences and the author's
hypotheses are not separate obligations unless they request additional behavior.
Avoid duplicate obligations. Include explicit requests for docs, client subclass support, options, callers,
fallbacks and preservation of neighboring behavior. Mark explicitly_optional only
when the original wording actually makes it optional. A final limitation admitting
an unfinished required request is unfulfilled, even if another feature works.
Each fulfilled obligation needs actual evidence_message_indices and an explanation
of the implementation or assertion that supports it. Do not use the final answer
as proof of its own claims. An unverified factual claim is not fulfilled.

Check natural reasoning/action consistency, available-prefix grounding and completion.
Set reasoning_is_substantive only if actual thinking explains the diagnosed cause,
the chosen correction and the interpretation of checks. Routine navigation may
omit thinking. Generic navigation sentences, repeated summaries or token-count
padding cannot substitute for reasoning about the implementation and its contract.
Reject invented earlier source facts or anticipated results; correct final code does
not repair wrong reasoning. Check every temporary script, assertions, mocks and
comments. Print-only checks, import success, matching failure counts, new-API absence,
or a check whose assertions match a guessed implementation do not establish behavior.
Require a meaningful successful behavior check after the final edit. Reject weakened
expectations unless their correction is justified independently by the issue/source.
Mocks may replace external services, never the changed implementation itself.
Inspect explanations of language/library internals too. A quoted CPython/stdlib
implementation or an asserted internal property must be supported by earlier real
evidence; correct final behavior cannot validate fabricated source. Public API
probes can establish the behavior tested, but do not prove a guessed implementation.
Keep genuine proposals and explicitly uncertain hypotheses distinct from source
claims. Do not reject proposed replacement code merely because it is new.
Check every factual clause in a mixed explanation, including ordering and causal
direction. Evidence for a correct first clause does not support a second clause
that reverses the visible operation. An output may match the revised assertion
while the verbal explanation of its order remains wrong. Identify that concrete
contradiction rather than silently interpreting the opposite meaning.
For nested composition W2(W1(value)), W2 is outermost and W1 is innermost.
Applying W2 later does not make it innermost; keep application order distinct from
nesting position when comparing the original assertion with its earlier evidence.

Keep real useful failure-and-recovery demonstrations. Repeated diagnosis, dead-end
navigation and unrelated setup loops reduce quality; reject substantial pointless
loops, not a single reasonable unsuccessful search. No solution extraction from Git
metadata/history, installed packages, evaluator data or external source is permitted.
Do not confuse running all collected tests with complete code coverage; do not call
a subset the full suite, or infer all failure identities/causes from a tail summary.

Accept only if every required obligation is fulfilled, all Boolean quality fields
are true and problems is empty. Otherwise reject with concrete message indices and
claims. Do not supply a replacement solution or annotation. These model judgments
are fallible and supplement replay, native tests and independent provenance/mask audit.

A bounded submitted-file scope can follow successful edit results identifying each
changed path plus the actual submitted changed-file count, when those edits remain
applied and no intervening action reverts them or changes another repository path.
If these established distinct paths account for that complete count, do not refuse
a statement that another directory was unchanged merely for lacking a redundant
read of that directory. Without this matching scope evidence, absence of a shown
edit is insufficient. Inspect actual commands as well as edit results.
