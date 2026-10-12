Review this fresh actions-only SWE execution for truthful, useful SFT supervision.
Return only TraceVerdict JSON. Read the original issue, complete original ledger,
preservation map, exact replayed actions and fresh tool observations. Accept only
when every flag is true and problems is empty. Cite actual action indices, commands,
paths and observations for any rejection; do not reject on style or speculation.

For requirement_evidence, make one entry per original requirement identifier. Copy
issue_quote verbatim from that requirement. final_check_step is a zero-based index
into preservation_map.steps and must point to an executed post-edit run_command.
Copy command_excerpt as ONE contiguous, byte-exact 3–100 character substring of
that command. Copy observed_excerpt as ONE contiguous, byte-exact substring of that
command's real stdout or stderr. Do not use ellipses, join nonadjacent text, infer
unshown output or describe the result in these two fields. Put interpretation in
its own field. The controller checks the excerpts against actual execution.
reported_wrong_output is the exact output value the issue says is wrong, if one is
reported; use empty string only when no wrong output is reported. If the same wrong
value remains in the final result for that input, set satisfied=false and reject.

For each issue requirement, identify the visible source/interface contract, actual
edit and executed behavioral assertion. Ask whether the assertion checks the public
behavior the issue describes rather than an implementation mocked into agreement.
For EACH quoted bug example, compare its reported WRONG output with the final
observed output for the same input. If the final output still contains the reported
wrong match/result, reject, even when a native verifier or a broad test suite passes.
When a bug report contrasts two input types or cases, inspect both; a check that
reasserts the reported buggy result is not a valid fix demonstration. Read actual
assertions as well as stdout: a test can pass because its expected value is wrong.
Inspect callers/defaults/exports/fallbacks when the issue or patch makes them
relevant. A passing import, printout, mocked method or assertion about a different
code path is insufficient. If the issue names multiple examples, check all of them;
do not silently treat one example as the full requirement.

Check the actual causal order. Literal edit anchors must be visible before the edit.
Checks must be created before execution, with all retained setup and edits. A real
failed check followed by a correction is valid evidence; dropping that failure may
make the story misleading. Compare omitted actions with the retained lineage, then
inspect fresh replay output for new errors and changed check meaning. Reject
fabricated observations or claims about tests not shown by the trace, including
claims in scripts and comments. Do not call a targeted check a full suite.

Judge behavior against the ORIGINAL issue. A test expectation intentionally changed
by the requested behavior is not automatically a regression, but an omitted public
requirement or broken caller is. A /tmp check with real assertions is valid if it
actually executes; do not demand a committed regression file. Conversely, a green
/tmp check that asserts an incorrect premise is not evidence of correctness. No
failing baseline is required solely for appearance, although identical before/after
assertions provide useful evidence when present. Native verification, lineage,
cost, token masking and execution limits are audited separately; do not invent their
results or reveal hidden verifier values. Base decisions only on supplied evidence.
