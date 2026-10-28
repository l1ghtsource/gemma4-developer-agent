# Original-task retention on eight pre-reviewed controls

The human prioritizes preserving suitable original tasks over gaining repaired tasks.
Measure unchanged source19 repository_review_v1 with zero repair rounds: only
accepted_original counts as retained. Use2workers,12model calls/48tool calls per
review, at most192calls. Thinking LOW,65536 completion including reasoning,
131072context,16384minimum plus1024reserve,T1.0/top_p0.95 remain unchanged. No retry,
truncation, task execution, old-answer input or full queue follows automatically.

Eight own-mined allowed originals from eight repositories were selected before model
calls. A deterministic hash order over887 short-issue/short-patch candidates supported
manual source screening. The first42 issue texts were inspected; complete selected
production/test diffs and relevant base/fixture context were reviewed. Exact identities,
prospective rationale and screening exclusions are in splits/prelabelled-controls.json.
No prior curation outputs selected the positives. Selection favors tractable fixes and
is neither heldout nor a representative corpus sample. Labels are reasoned expectations,
not infallible semantic truth. They never enter model messages.

Retained native verification reports bind matching issue, patch, test and snapshot
hashes and two base/test-only/gold repeats with required failures becoming passes.
No new execution is performed. Prior native validity is not official-harness audit or
proof of semantic cleanliness. Initial preparer incorrectly required every baseline
P2P test to pass with new tests alone. Outlines strengthens an existing test, so the
same ID is both baseline P2P and F2P (pass/fail/pass). Distinct preparation v2 follows
the existing verifier contract, preserves the failed helper, keeps all8 controls and
checks test-only pass for remaining P2P IDs. This was before job creation or HTTP.

Primary metric: accepted_original divided by all8 frozen controls. Every unresolved,
technical, unsupported or rejected row counts as operational loss. Inspect any semantic
rejection against the prelabel and original source; report disagreements without
removing or replacing tasks after outcomes. Repairs cannot inflate this metric.
Unexpected loss blocks full collection under the stated priority. Even8/8 cannot
establish near-perfect population recall. Preserve all raw outcomes and costs.

Node job: .runtime/diagnostics/task-curation/20261026/corpus-v1/retention-original8-v1.
Registration3682b431,422 input pins, source19 unchanged. Closed once, controller exit0; all owned processes gone.


Result: 4/8 accepted_original (pre-commit-hooks, outlines, pyupgrade, seriousdb).
The other four are review_budget_exhausted: diff-cover, mashumaro and petl in test
review; MyST-Parser in reference review after its test review passed. No semantic
rejections, technical failures or repairs. These unresolved rows still count as
operational loss: half this prospective control set is absent from the accepted
export. Original records remain intact. This is not a corpus recall estimate.

All121 requests have unique costed responses:1934282prompt and97450completion tokens,
including85533reported reasoning tokens; zero unknown, uncosted or non-success calls.
Exact-source replay v2 passed1325unchanged pins, identical tool histories and wrapper
prompt counts. Initial reader v1 failed because it treated recoverable premature
submit_review attempts as final submissions; its failure is retained. Two such
attempts were correctly refused until whole required files were read. This was an
audit-reader defect, not a producer technical failure.

Selected source inspection confirms complete required files were already available
in all four unfinished reviews. Additional overlapping reads and peripheral searches
continued through the last turn. The initial remaining-call count is never refreshed;
no final submission turn is reserved. Some reasoning speculates about remembered
upstream/gold behavior without receiving that source. Accepted labels do not certify
every rationale. More budget alone is not proven sufficient.

Decision: do not launch full collection. First make review finalization explicit and
keep judgments grounded in supplied source; test retention again in a new registered
run. Repairs remain secondary. The prospective labels and all eight denominator
entries remain unchanged. No new pipeline implementation or inference follows this
check. Audit/review hashes and full costs are in metrics.json; selected review records
its exact reading limits. No fresh native execution or training qualification.
