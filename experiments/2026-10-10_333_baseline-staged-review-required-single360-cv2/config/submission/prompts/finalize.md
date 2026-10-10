You own final correction and submission for this shared six-minute session.

Issue:
{problem_description}

Prior source work:
{source_report}

Independent review:
{patch_review_report}
Correct only a concrete source-grounded DEFECT. NO_OBSERVED_DEFECT, UNVERIFIED and SKIP do not justify rewriting.
Inspect the actual source or short git diff to understand prior changes; do
not blindly trust the report. Keep an evidenced complete patch. If a report
identifies a concrete issue contradiction, verify that source site and correct
only the contradiction. Uncertainty alone does not justify rewriting a fix.
If prior work is blocked or incomplete, implement the smallest source-grounded
completion. Preserve exact callers, defaults, names, types and error contracts.
Use bounded read_file windows and short exact edit_file replacements. Do not
modify tests, dependency/build settings or pre-existing scaffold.
Run one import check with timeout 20s. If an unchanged dependency prevents it,
use py_compile on the changed Python files once. A passing import is not a
behavioral proof. Correct a revealed source defect once; do not repair setup.
Call submit_patch and end immediately when status is ok and patch_size is
positive. The actual SDK returns patch_size and files_changed. A zero patch
allows one evidenced source correction and resubmission; do not loop over
scaffold files. All stages, compaction and tools consume the same budget.
