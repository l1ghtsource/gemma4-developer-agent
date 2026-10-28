# Repository-aware review of two original tasks

The human asked to test the implemented repository-aware pipeline after stopping399.
This run uses frozen source19 repository_review_v1, with ordinary list/search/read
function calls, separate test and reference sessions, at most one minimal repair
and fresh source-only rejudge. Original tasks are kon72 and django-tenant-users848,
selected because399 reported missing repository context. They are development-exposed,
not heldout or a representative sample. Only original corpus rows are inputs; no
old answers, derived candidates or previous verdicts reach the model.

Two workers,12 model calls and48 tool calls per session, one repair round, at most120
model calls overall. Thinking LOW stays enabled;65536 requested completion including
reasoning,131072 context,16384 minimum completion and1024 reserve. Temperature1.0,
top_p0.95, no retries, evidence/history truncation or automatic full-queue continuation.
Each HTTP call retains its3600-second timeout; no overall12-hour controller deadline.
No repository execution, trajectories or training is performed.

Local implementation passed3903 tests (3 skipped), including34 new tests. The official
Linux full mocked multi-turn repair route passed. Initial serving proof failed because
its API validator mutated the request object by renaming reasoning_content; the
separate corrected proof validates a copy and confirms all12 original native-tool
wrappers exactly match installed tokenization. Source19 was unchanged and the first
failure remains. The live two-case synthetic control completed26 costed requests in
51 seconds with no technical failure: correct tests accepted, vacuous function-object
assertion repaired to an actual value comparison and accepted by fresh reviews.
Fixture and dependency files were read. Selected review inspected all seven final
submissions and the complete tiny source/repair; no task execution or universal truth
claim. These are readiness checks, not a corpus-quality estimate.

Inspect both outcomes, all repairs and relevant actual source before deciding whether
to broaden. Confirmed false acceptance or technical failure blocks broadening; genuine
unresolved semantics may remain. Track retrieval/budget/provider failures separately.
The comparison changes interaction and budget as a bundle, without paired RNG or equal
consumed compute. No full-scale clearance follows from these two cases.

Node job: .runtime/diagnostics/task-curation/20261026/corpus-v1/repository-pilot2-v1.
Status: completed once; controller exit0 and both owned groups absent. Never resume stopped399.


Actual entry was2026-10-28T23:10:29Z; closure23:11:55Z,86.13seconds. Both rows closed:
one accepted_original (django-tenant-users848), one review_budget_exhausted (kon72).
All29 requests have unique costed responses:485675prompt and14647completion including
11624reported reasoning. No technical_failure, unknown, uncosted, non-success or
truncated response occurred. No repair was attempted. Two exposed cases cannot
estimate a corpus error rate.

The exact-source audit passed with614 unchanged pins. All29 native request/history,
source observations, provider IDs and usage reconcile; prompt counts match the
actual server exactly. This establishes mechanics, not semantic correctness.

Selected review rejects broadening. Django fixture lookup worked: the reviewer read
the fixture plugin and provisioning code and resolved the prior context limitation.
But its unchanged issue retains a Possible Fix section containing the exact production
replacement, `UserTenantPermissions.objects.get(profile=user_obj)`. The test reviewer
reported no issue-disclosure problem despite its policy requiring that check. The
saved accepted_original label remains; it is not a cleaned task.

Kon used all12 calls for source inspection and never submitted a decision. Its trace
includes relevant tests, implementation and callers, then overlapping reads and
changelog/builtin lookup. The last two reasoning messages speculate about absent gold
and inline-comment behavior. Session input announces12 remaining calls only once and
never refreshes that count; no finalization turn is reserved. These are concrete
stopping-policy weaknesses, not proof that merely increasing budget fixes the task.
Its outcome is incomplete review, not a semantic rejection or evidence of a bad task.

The selected inspection covered the Django issue and complete test/production diffs,
fixture files, both final submissions and their reasoning, all Kon action lists and
its final two reasoning messages. It did not read every native reasoning token or
execute repository code. Reports remain on node under completed-audit-v1 and
selected-review-v1, with a verified compact mirror. Keep repository access; address
simple disclosure separation and finalization before further collection. No new
profile, model run, full queue, training or automation resume follows this result.
