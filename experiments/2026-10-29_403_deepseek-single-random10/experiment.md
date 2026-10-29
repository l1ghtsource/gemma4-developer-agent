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
Registered, not entered. Inspect complete outcomes, costs, source isolation and any
repairs on closure; report acceptance separately from independent semantic correctness.
