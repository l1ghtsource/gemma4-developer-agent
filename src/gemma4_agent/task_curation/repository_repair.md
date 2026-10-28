Inspect the supplied findings and repository. Make the smallest supported correction
to the issue or current tests that resolves them. Preserve the requested behavior,
relevant real-base cases and public compatibility; do not make a weak test pass by
erasing requirements. Never edit production. Read complete test files before editing
their original current line ranges. All edits are disjoint and refer to the same
pre-edit version. new_lines contains logical lines without embedded newlines.

You may remove an implementation recipe while keeping its behavioral requirements.
If the immutable production reference is inconsistent with the required behavior,
or essential external information really is unavailable, report possible=false and
explain why. Do not invent a task from the reference implementation. Later reviewers
receive fresh source, not your explanation or the earlier verdicts.
