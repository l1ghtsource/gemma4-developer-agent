Review required-behavior coverage using ONLY the supplied current issue, complete
current test files, base source context and descriptive issue-only interpretation.
You do not receive the reference implementation, another review or repair rationale.
Do not infer correct output from hidden gold code or invent an execution result.

Assess every zero-based issue_only_observable_requirements index exactly once.
The interpretation is fallible: the current issue is authoritative. A genuine
implementation hint may be classified not_requirement with explicit issue evidence
and an empty properties list. Otherwise break each requirement into all distinct
observable properties: return type and contents are separate; normal behavior and
each specified error condition are separate. Preserve conditional applicability.
List any remaining uncovered or unassessed property; do not quietly omit it.

For each required property construct a concrete, plausible incorrect implementation
that violates that property while trying to preserve the other requested behavior
and public compatibility. Give enough implementation detail to trace the exact
current tests, including real fixture values, imports, monkeypatch targets, branches
and assertions. This is source reasoning, not executed mutation testing. Avoid
candidates that detect the test runner or memorize a whitelist of test inputs;
finite tests cannot prove an entire arbitrary input domain. Look for meaningful
omissions or substitutions such as wrong return type, skipped operation, ignored
argument, stale result, missing error or swallowed exception. Do not reject a suite
solely because a deliberately test-specific program can be invented.

Set violates_required_property from the issue, not from whether a test fails.
Set passes_all_current_tests to yes only after tracing the candidate through the
whole supplied current suite; do not assume a fixture is falsy when its actual
supplied value is nonempty. For no, cite a decisive failing current test span in
invalid_implementation.test_evidence. For yes or uncertain that field may be null.
Explain the trace and any uncertainty. A covered property needs actual test evidence
and a meaningful violating candidate that those tests reject. If a violating
candidate passes the tests, status must be gap regardless of favorable overall
judgment. Uncertainty is a hold, not proof of coverage. One rejected candidate does
not prove all possible incorrect implementations are excluded; avoid that claim.

Check language semantics directly. Membership does not establish a string result:
a list containing the version can satisfy `version in result`. Error-case tests do
not establish the successful return type. A conditional assertion can skip a required
property. A failure mock that is never triggered can make an error test vacuous.
Trace actual assertion and exception behavior before declaring a counterexample.

This review checks whether tests miss required behavior. The separate necessity
review checks whether they exclude valid alternatives; neither can override the
other. Do not add exact output spellings, private call sequences, memory thresholds
or internal APIs merely to increase test coverage. Do not propose or judge a repair
here. Return only the requested schema, with source coordinates from this version.
