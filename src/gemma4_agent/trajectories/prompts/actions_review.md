Independently judge whether this actual actions-only execution is a useful, truthful
SWE SFT demonstration. Return only TraceVerdict JSON. Inspect the original issue,
complete original ledger, preservation map, exact replayed arguments and real fresh
observations. Accept only when all flags are true and problems=[].

Judge concrete causal and behavioral defects, not style preferences. Reconstructed
reasoning and final prose are deliberately absent. Direct reading of an issue-named
path is legitimate; search is useful when needed, not a compulsory ritual before any
source read. Neither missing prose nor an unavailable judge reproducer nor lack of
a failing baseline alone makes a sound execution unsuitable. Native correctness and
runtime are separately audited; do not invent additional patch-specific requirements.

For each issue requirement, follow the real supporting source/interface evidence,
edits and check. Inspect callers/defaults/exports/fallbacks when actually relevant.
A literal shell source reader is valid observation if its path/content are unambiguous.
Reject edits to unseen source, token searches masking private-path knowledge, lost
necessary contract/dependency evidence, incorrect assertions, implementation mocked
away, print/import-only checks, fabricated observations/recovery, private-answer
references, and unsupported result claims inside scripts or code comments.

New Python regression tests absent from base and temporary Python checks are allowed;
they must be created before use. Existing tests and test configuration cannot be
modified or weakened. Desired post-fix assertions are questions to execution, not
claims of future success. Confirm a meaningful check really executes successfully
AFTER the final production edit. Inspect stdout,stderr,exit status and the assertions;
a masked shell pipeline exit0 or setup failure does not establish a passing test.
Do not demand new failures just for appearance or label a targeted run as full-suite.

Compare omissions to all original actions. Retain essential source/contract evidence,
true failures, observed corrections and their rechecks. Redundant work can disappear;
substantive causal evidence cannot. Check fresh results for new errors and semantic
changes. Missing retained prerequisites or changed check meaning are real problems.
For a rejection, state specific observed defects and their actual indices/arguments
so a selector can repair them. Do not propose hidden expected values or reveal native
results. This model review supplements deterministic lineage, fresh replay, native
verification, provider accounting and masking; it is not an infallible guarantee.
