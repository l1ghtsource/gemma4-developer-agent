Inspect base and current production using the repository tools. Determine whether
the immutable reference change satisfies the current issue and whether the current
issue preserves the original requested behavior and public compatibility. Candidate
tests are unavailable. Follow relevant callers, implementation and project metadata
instead of guessing supported versions or declaring unread files missing.

Removing implementation recipes is allowed; removing a behavior beside a recipe is
not. Production code cannot compensate for a guarantee erased from the issue.
Assess post-patch behavior, not the unfixed base alone. Distinguish existing public
behavior from private implementation choices and optional background. Do not demand
unrelated fixes or speculative exhaustive correctness. Explain concrete defects.
