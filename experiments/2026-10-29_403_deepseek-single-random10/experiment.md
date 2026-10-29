# Single review on ten seeded random originals

The human requested disabling the separate reference-patch judgment and a fresh
random10 smoke. Source21 repository_review_v3 uses one issue/test judgment; a concrete
problem may receive one repair and one fresh judgment. Original/current issues remain
visible together, while gold production and old verdicts stay outside test review.
Acceptance does not verify the reference implementation. Native/training flags remain false.

All4812 frozen allowed corpus rows were ranked by SHA256(seed + NUL + task_id),
seed2026102901, taking the first10 without replacement. No length, difficulty, source,
prior outcome or native-health filtering. Selected IDs, ranks and source hashes were
saved before model calls. This selection includes4own,3rebench,3smith tasks; it is not
paired with402 and has no assumed-positive labels. All10 stay in the denominator.
A preliminary sampling reader split an embedded Unicode line separator and failed
before creating the selection; physical JSONL iteration corrected this without changing
the seed. No model input or old data was altered.

Two workers, at most one repair/task, no fixed model/tool/global-call cap or controller
deadline. Thinking LOW,T1.0/top_p0.95,65536requested completion including reasoning,
131072context,16384minimum completion and1024reserve. HTTP timeout3600s. No retries,
source truncation, output salvage, task execution, training or full-queue launch.

Local3932tests passed with3skips, plus lint/format/types/docs/splits/precommit. Frozen
source21 inherits exactsource20 except maintained task_curation/tests changes.
Official3.12.15 proof passed39synthetic HTTP calls:1original,3repair,35uncapped lookup.
The first serving proof stopped on a real oversized selected input; failure retained.
A separate serving-only measurement checked all39mock wires and all10original inputs,
retaining every context outcome. No model/task execution occurred in these proofs.

Infoblox-client (index2) needs245766input tokens and will be refused before HTTP,
with no replacement. The other9initial payloads require7641–48239tokens and fit the
full65536answer budget. Later lookup/repair can still exceed physical context.
This known limitation is part of the smoke result, not evidence of a bad task.

Registration c6ec6cb5,408pins; source21code187cb598,
manifestef4ce2c41a0faa45a23eacfc407c7fd305a8ec509d732b86b11a3ecb33aeea7a.
Job .runtime/diagnostics/task-curation/20261026/corpus-v1/single-review-random10-v1.
Entered once at2026-10-29T08:42:47.927405+00:00, owner1647256/controller1647257.
Inspect complete outcomes, costs, source isolation and any repairs on closure; report
acceptance separately from independent semantic correctness.


## Completed smoke

Closed once2026-10-29T09:03:16.285906+00:00, controller exit0, owner/controller
groups absent,1228.360seconds. Five accepted originals (pygls,openapi-core,parso,
ssort,OpenFermion), two repaired candidates (Grafanalib tests,pyglet issue), one
physical context refusal (Infoblox), one semantic rejection after repair (autograd)
and one impossible repair under immutable production (LensKit). Zero task technical
failures. All10 originals remain retained; these labels are not native correctness.

All67requests have67unique costed responses:2764362prompt and234692completion tokens,
including225272reported reasoning tokens. Zero unknown/uncosted/non-success/duplicate
responses; all finish reasons tool_calls. Separate reference review was never called.
No matched speed/quality comparison against402 is claimed for this different cohort.

Grafanalib's original example runner did not assert the requested JSON mapping.
The repair retains existing checks and adds direct field/value assertions. Pyglet's
issue-only repair removes the WeakMethod mechanism hint while preserving liveness,
registration/removal compatibility and the reproduction. Autograd's original example
uses real NumPy and the wrong input shape; its rewritten issue adds an implementation
prescription, which the fresh review catches. No second repair or old-answer salvage.
LensKit's requested no-k normalization conflicts with both its current test and the
immutable reference; that reference changes only explicit-k ordering. Selected actual
source inspection supports this conflict. No task code was executed.

Saved-data inspectionv2 verifies408registered input pins,558closed files, all request
and provider journals, usage, response IDs, transcript identities, export identity,
production immutability and repair-report links. It is not a new tokenizer proof or
independent source-view replay. Inspectionv1 compared formatted file hashes with
canonical report identities and failed; preserved separately. Correctedv2 uses the
producer's canonical identity and agrees. This reader failure is not a task failure.

Manual review read all10 outcomes/issues and final judgments, all4repair submissions,
both accepted changes and selected original tests/source. It did not read every large
source file, native reasoning token or positive clause. The random selection has no
independent positive labels:5accepted originals is not a retention-recall estimate.
Keep the requested single-review mode; no full queue follows automatically. Oversized
source handling and repair-added hints remain observed limitations.
