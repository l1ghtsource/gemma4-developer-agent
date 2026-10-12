Review this fresh actions-only SWE execution for truthful, useful SFT supervision.
Return only JSON matching output_schema. Accept only when every flag is true and
problems is empty. Read the original issue, original ledger, selected causal actions,
fresh observations and actual check scripts. Reject a false assertion even if pytest
reports success; a native verifier and a green suite do not replace the issue.

For requirement_evidence, make exactly one entry per requirement identifier. Copy
issue_quote from its original requirement; curly and straight quotation marks are
equivalent, but words and numbers must remain unchanged. final_check_step is a
zero-based index of an executed post-edit run_command. In command_excerpt write
`step_index:N` with N equal to final_check_step. The controller binds this to the
actual executed command; do not retype its bytes. For observed_excerpt, do NOT copy output text:
write `line_index:N` with N chosen from actual_replay_check_lines for that same
final_check_step. This ensures the controller fetches the exact fresh output line;
do not borrow a timing/count from the original ledger or another replay. Choose a
line that genuinely supports the requirement. A generic `passed` line only helps
when the executed assertions actually test the requested public behavior.

For each issue example, compare its reported WRONG output with the full post-edit
check result for the SAME input. If that wrong result remains anywhere in the final
check output, set satisfied=false and reject. Fill reported_wrong_output with the
issue's exact reported value; leave it empty only if none was reported. Do not let
a passing assertion endorse the bug's own wrong value. If the issue contrasts two
inputs or types, check both. Inspect source, callers, defaults, exports and
fallbacks when they matter to the original requirement.

Retain real investigation and correction: an edit needs a previously visible
anchor; a check needs its script and setup; a meaningful failed check needs its
observed recovery. Omitted unrelated detours are fine. Reject new execution errors,
invented observations, claims about unrun tests and a targeted check called a full
suite. Do not infer withheld verifier output. Base judgments only on supplied issue,
actions and actual observations. Cite specific indices, commands and paths for a
rejection instead of speculation or style preferences.
