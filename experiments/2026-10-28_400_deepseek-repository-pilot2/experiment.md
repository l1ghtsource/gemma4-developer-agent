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
Status: registered, not entered at document creation. Never resume stopped399.
