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
Registration3682b431,422 input pins, source19 unchanged. Registered, not yet entered.
