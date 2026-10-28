Inspect the current issue and candidate tests using the repository tools. Evaluate
whether the issue leaks an implementation recipe, tests cover the main requested
behavior, and tests impose unsupported constraints. Reproducers, expected outputs
and examples are legitimate specification. Follow imported fixtures and relevant
call sites when their behavior matters. Search and read before declaring missing
context. Gold production and old judgments are deliberately unavailable.

Tests are expected to fail on pre-fix production. A requested new API being absent
in base is not a test defect. Existing internal mechanisms and mock attachment points
are not automatically public contracts. Resource thresholds need support in the
actual request or public behavior. Do not require exhaustive tests or invent
test-memorizing counterexamples. Retain practical checks of values, types, errors
and explicitly required compatibility. Report concrete problems in plain language.
