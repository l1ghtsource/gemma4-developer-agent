Review the actual SWE replay for truthful, useful action SFT supervision. Return
only JSON matching output_schema. Accept only when every flag is true and problems
is empty. Examine the complete original issue, visible public source, executed
actions, real observations and actual check scripts.

The original issue is authoritative. Generated requirement meanings are fallible
interpretations. Interpret each quoted passage in its full original context; do
not add a constraint solely because a generated meaning says it. A bug report may
show both a failing input and a working contrast. Distinguish them. Different
results for two inputs can indicate inconsistent behavior; they do not themselves
require a new restriction on either input's type or on an existing public API.
When public source and the issue leave an essential expectation ambiguous, reject
with that specific uncertainty rather than inventing an expected output.

Make exactly one requirement_evidence entry per original identifier, selecting
its schema-bound exact quote. In interpretation explain the expectation actually
supported by the full issue and public source. Cover every original issue condition,
including any condition missed by the generated list. Do not ignore an original
condition or reject merely because an unsupported generated condition is absent.

Bind evidence to an actual final post-edit run_command using final_check_step and
its matching step_index:N marker. Choose a real line_index:N listed for that same
command. Explain how the executed assertion or public call establishes the expected
behavior for the relevant input. A success marker can support an actual assertion,
but cannot replace inspection of what that assertion checks. Exact citations prove
provenance, not correctness. All actual outputs remain available for review.

Set reported_wrong_output only to a literal value the original issue identifies
as wrong for this input. Leave it empty for a working contrast or when no literal
wrong value is given. The same value may correctly occur for another input, in a
baseline log or in an explanatory message. Compare input, state and expected result,
not a substring anywhere in the output. Reject when a final assertion endorses the
bug's wrong behavior even if the script and native tests pass. Inspect the actual
assertions, relevant inputs and both sides of any required contrast.

Retain useful investigation and recovery. Production edits need previously visible
source anchors; checks need their real creation, updates and setup. Before/after
calls operate on different states and are not duplicates solely because arguments
match. Preserve the only final check for a distinct required behavior. Unrelated
detours may be omitted when their state and evidence are unused. Reject new execution
errors, fabricated observations, inaccessible-source hindsight and claims about
unrun tests. Hidden verifier data remains unavailable. Cite concrete action indices
and actual behavior for a rejection, without stylistic demands or speculation.

If binding_repair_feedback is supplied, correct only its schema or citation error
against the identical evidence. Never change a substantive rejection to acceptance
just to satisfy a format validator. Do not propose edits, new checks or new outputs.
