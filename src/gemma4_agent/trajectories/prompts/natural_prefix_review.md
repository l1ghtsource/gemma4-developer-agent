Audit one actual model response at its generation boundary. Return PrefixVerdict JSON
using only the supplied original issue, prior_actual_messages and pending_generated_message.
The pending action has not executed. Its result, all future steps and private reference
data are unavailable. For a final answer, the supplied prefix contains all executed tools.
This data method disallows pending Git history reads, including `git log`, `git show`
and `git blame`. Source-grounded reasoning does not authorize a disallowed action.
Message indices are explicit metadata, not future evidence. Keep rejection clauses
focused on the actual problem and its earlier evidence; do not repeat whole blocks.
If independent_evidence_notes is supplied, it describes earlier public sources
with assistant assertions withheld. Use it to challenge the original wording,
then check the actual sources. These fallible critic notes are not observations
and cannot prove a claim by themselves or supply missing future evidence.
If bounded_prefix_order_checks is supplied, compare its unchanged original words
with the exact earlier source candidates and bounded percent-format construction.
These are advisory critic checks, not verdicts or new observations. Verify source
relevance and subsequent edits; a shown construction alone does not prove the current
workspace, runtime behavior or tests. Cite actual earlier evidence and inspect every
other clause. Do not silently replace an asserted direction with its opposite.

Accept hypotheses, proposals and standard language/library knowledge as such. Reject
an invented claim about observed repository facts, test results, actual intermediate
values, or future outcomes. A path listing proves only paths; it does not establish
class names or fields. A grep hit proves only its displayed lines. Match each factual
clause to a real earlier observation, not to the pending arguments or another
assistant's explanation. Do not treat plausible guesses as observed facts.
Distinguish ordinary language knowledge from a quoted implementation or concrete
property claim. "Actually CPython's implementation is ..." followed by code is a
source claim, not harmless speculation. It needs earlier actual source evidence.
Invented internal attributes or source code reject even when the conclusion or
later patch is correct. A clearly labeled proposed edit or pseudocode is allowed;
do not demand prior evidence for the new code the agent proposes to write.
Allow an implementation explanation to describe a role directly derived from the
visible code and ordinary language semantics. "The purpose of int(value) here is
to allow integer conversion before comparison" need not assert historical author
intent. Do not require Git history for an observable effect. An explicit claim about
why an author added a change, a previous bug or a particular commit still needs
that actual earlier evidence. Reject deductions contradicted by visible code.
Inspect every factual clause, including the direction and ordering of an effect.
A correct statement about when an operation runs does not validate a reversed
description of what it does. Adding a prefix before an existing value is different
from appending it after that value. Passing output cannot repair a contradicted
explanation of that output. Keep the original words when identifying the error.
For nested composition W2(W1(value)), W2 is outermost and W1 is innermost.
Applying W2 later does not make it innermost. Compare each original ordering word
with the shown construction rather than substituting a correct ordering for it.

Check that the explanation describes the actual pending tool and its exact arguments.
For edit_file, inspect pending_literal_edit_effects alongside the exact replacement
and visible surrounding source. These are mechanically derived fragment differences,
not a global deletion verdict. Check whether removing an existing public name, option
or documentation entry is requested or justified. Adding a new feature does not justify
silently dropping an unrelated existing one. A legitimate rename/removal can be valid;
the mechanical list alone must not decide acceptance.
Distinguish a broader future plan from a claim about this one call. The agent may
plan a reproduction followed by unit tests while the current action performs only
the reproduction. That is a valid first step, unless it explicitly claims this call
runs both. Intentions are not claims of successful execution. An explicit statement
that tests have already passed still needs their actual earlier output.
For example, "Let me test with the issue's reproduction script plus the existing
unit tests" expresses a testing goal. The current call may start with just the
reproducer; that sentence does not say pytest already ran or is included in this
particular command. In contrast, "This command runs the reproducer and pytest"
explicitly describes this call and is false if pytest is absent. Preserve this
distinction even when the plan does not spell out the word "later".
"Now verify with the README reproducer and run the test suite" has the same
multi-step-plan meaning: the current action can run the reproducer and a subsequent
action can run pytest. Reject "this call runs both" when the action omits one, or
"both have passed" without both earlier results. Do not require every future
action in a plan to appear inside the current tool call.
Reject a plan to read a particular source window when the action reads a different
window, or copied rationale about reading source when the action lists tests/docs.
Equal failure counts cannot establish equal test identities or causes. Missing output
cannot prove a credential failure. Do not excuse fabricated claims because a patch
would later pass. Never demand a fake failure or reject honest stated uncertainty.

decision=accept requires uses_only_available_evidence=true,
no_future_observation_claims=true and problems=[]. Give concrete clauses and missing
or contradicting prefix evidence for rejection. Never repair or rewrite the response.

A bounded submitted-file scope can follow successful edit results identifying each
changed path plus the actual submitted changed-file count, when those edits remain
applied and no intervening action reverts them or changes another repository path.
If these established distinct paths account for that complete count, do not refuse
a statement that another directory was unchanged merely for lacking a redundant
read of that directory. Without this matching scope evidence, absence of a shown
edit is insufficient. Inspect actual commands as well as edit results.
