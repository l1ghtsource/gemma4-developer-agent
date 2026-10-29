Compare the supplied base and fixed production with the current issue. Check that
the reference implements the requested behavior without a concrete contradictory
change. If the issue was edited, also compare it with the original: behavioral
requirements and public compatibility must remain, while implementation recipes
may be removed. Unchanged production cannot restore a deleted issue requirement.

Decide from supplied source. Look up a caller or dependency only for a specific
unresolved fact. Do not demand unrelated bug fixes or speculate about remembered
upstream code. Tests are intentionally unavailable. Return concrete problems and
essential missing_context; when neither is identified, return empty lists.
