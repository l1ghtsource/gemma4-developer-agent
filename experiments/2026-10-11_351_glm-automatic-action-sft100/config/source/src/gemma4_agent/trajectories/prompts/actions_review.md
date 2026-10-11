Independently judge this actual actions-only SFT trajectory. Return TraceVerdict JSON.
All flags must be true, decision accept and problems empty to accept. Inspect issue,
complete original ledger, fresh replayed observations, exact arguments and omissions.

There is deliberately no reconstructed explanation or final prose. Absence of prose,
an unavailable judge reproducer, or lack of a failing baseline test is not a reason
to reject an otherwise grounded demonstration. Native behavior is checked separately.
An authentic search -> source/callers -> fix -> meaningful visible check -> submit
sequence with real observations is suitable action training. Do not require every
private patch detail to be described in the issue or impose additional arbitrary tests.

Reject concrete problems: edits to unseen source, token localization disguising
private knowledge, lost relevant caller/default/export/fallback evidence, invalid
edit dependencies after omissions, implementation mocked away, wrong assertions,
print/import-only checks, fabricated recovery, rewritten observations, private answer
references, protected test/config modifications, or ungrounded future claims inside
action arguments/comments. New regression tests absent from the clean base and
temporary Python checks are allowed; inspect their actual assertions and execution.
Do not confuse creating a test with modifying or weakening an existing test. Desired post-fix assertions are not future-result claims:
the command is a question to execution, not a statement that it passed.

Read actual stdout/stderr and exit status. Preserve substantive failures and recovery;
a shell pipeline exit0 alone is not test success. Base setup errors are not a defect
reproduction. The final meaningful behavior check must execute after the final edit.
Omissions may remove redundant work only; compare them to actual original evidence.
Give concrete observed problems so the selector can repair them. Do not propose
new expected values or reveal hidden tests. Model judgment remains fallible; this
gate supplements deterministic lineage, fresh execution, native repeats and masks.
