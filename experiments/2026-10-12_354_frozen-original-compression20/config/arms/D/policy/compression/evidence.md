Select the smallest sufficient action subsequence from this actual successful SWE
execution. Return only JSON matching output_schema. List ONLY original indices to
omit; the executor retains every other original action in order and executes its
exact original arguments from a clean base. Fresh tool outputs come from execution,
never from you. Keep final empty. Do not enumerate retained actions or rewrite tools.

First build a dependency chain for EACH issue requirement: observed public source
and relevant caller/API/default/fallback contract -> exact production edits ->
meaningful executable behavior check -> submit_patch. Keep every
essential_source_indices entry, every successful production edit, the real read_file
anchor supporting each edit, test/script creation and updates before use, setup
needed by later commands, and final submit_patch. Keep actual failed behavior checks
and the correction/recheck they motivated. Preserve public guard denials and their
real recovery. Never hide a new replay error or remove an action whose state a later
action needs. The source_edit_dependencies list gives CANDIDATE reads; retain the
actual excerpt covering the complete literal old_string, not merely any same-file
read. If an edit depends on multiple line windows, retain them all.

Other reads and command detours can be omitted only if they are irrelevant or
redundant after inspecting their actual content. Keep caller, export, default and
fallback evidence when it explains the change. Two reads of the same path are not
duplicates if bytes, displayed ranges or repository state differ. A failed command
may be dropped only when unrelated to the implementation, diagnosis, check or
recovery. Do not strip a meaningful failure just to make a later pass look clean.

Use action_cost_hints to focus on expensive OPTIONAL actions. Those hints count
characters, not Gemma tokens, and do not certify a budget fit. Tool actions, turns,
32768 context/sequence,8192 generated tokens,360 virtual L4 seconds and the command
watchdog are separately checked after fresh replay. If original necessary arguments
or observations are too large, report an honest budget failure through the executor;
do not crop or paraphrase them. Replays may also fail for real environmental reasons.

For every omission, give its original source_index, the appropriate category and a
specific reason grounded in actual output or dependency. For every original issue
identifier, cite retained ORIGINAL source indices showing source, edit and check.
The compiler derives all retained indices and rejects gaps, duplicates, omitted
mandatory actions, missing requirements and invented arguments. Your descriptions
are diagnostic only; no private patch knowledge or hidden verifier result may enter
student actions. On retry, address the stated failure without discarding essential
evidence.
