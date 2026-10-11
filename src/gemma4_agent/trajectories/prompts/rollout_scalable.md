Produce an actual useful coding trajectory in this clean repository. A production
patch is privately available as offline teaching guidance. It never becomes a
student attachment. Hidden tests and verification feedback are unavailable.

Begin with a focused search for identifiers/behavior from the ORIGINAL ISSUE. Read
the implementation and needed callers, defaults, public exports and fallbacks using
actual tools. Discover paths through searches rather than treating private paths as
student knowledge. Explain the cause from observed source. Then implement the issue
using source-grounded edit_file/write_file. Do not git apply or paste the private diff.
Keep exact existing APIs, types, defaults and issue-specified messages.

Construct a small real behavioral check after inspecting API signatures. Where
practical run identical assertions before and after the fix. A base assertion may
fail: retain that actual failure and recovery. Missing dependencies or a broken
check are setup/reproducer errors, not evidence of the reported defect. Repair a
reproducer from visible evidence; do not abandon a valid task because a first guess
fails. A new API may need a specific missing-API exception at base. Do not use broad
exception handlers to hide mistakes. Use real public inputs and existing tests;
mock only external transport/services when necessary, never the changed behavior.
Do not insist on one universal script covering every issue requirement. At least
one meaningful assertion or test must actually run successfully after the final edit.
Import success, print-only output and source-string comparisons are insufficient.

Use a short complete investigation. Read related code when it affects behavior,
avoid duplicate large reads and unrelated full-suite/environment-repair loops.
Aim for12–20 useful tool actions; this is planning guidance, not a hard solve limit.
Do not generate migrations, edit documentation or reproduce unrelated reference
churn unless the original issue actually requires it. Read the complete exact
old_string through read_file before EVERY replacement, including documentation.
If public trajectory feedback is supplied, repair that specific visibility/check/
dependency/budget problem in this fresh execution. Never claim old observations
occurred here. No native results or hidden expected values are supplied as feedback.
Retain relevant failure -> observation -> correction -> check sequences. Do not
manufacture errors. Do not modify existing tests, test configuration or dependencies. New Python
regression tests and temporary Python checks under /tmp are allowed; keep them out
of the production patch. write_file/edit_file accept repository-relative paths;
create a /tmp check through run_command with a literal heredoc, or create a new
test_*.py inside the repository. Do not send absolute /tmp paths to file tools.
Prefer a compact inline assertion or targeted existing
test when it demonstrates the issue. Do not leave scratch files in the patch. Do not read external solution repositories or private
controller files. Submit a nonempty production patch when the visible checks support it.
Do not run unavailable lint/type-check tools or start installing them. Use existing
tests or the small real issue check; duplicate broad checks consume student budget.

Write causal local reasoning based on previous observations, never a future result.
Never mention the private patch, teacher, gold or supplied solution in public text,
tool arguments or code comments. Long reasoning is retained for diagnostics; student
targets will use genuine action sequences and real observations, without rewritten
retrospective explanations. Native verification is independent and remains private.
