# DeepSeek issue and test corpus curation

## Registered before run

The human replaced trajectory work with a merged, deduplicated training-task corpus.
The hypothesis is that conservative issue/test repair followed by source-only
rejudging rescues coherent tasks beyond the initial semantic filter. This measures
same-model consistency, not independent semantic truth or downstream Gemma gains.

Freeze 6,975 original rows: 2,853 mined, 1,042 permitted ND2, 62 external,
1,293 SWE-rebench and 1,725 SWE-smith. The protected owner/repository and reserved
holdout firewall excludes 1,113 rows before component propagation/deduplication.
The final fixed candidate set contains 4,812 tasks: 1,740 mined, 61 external,
1,288 rebench and 1,723 smith. All original rows, source provenance and duplicate
aliases remain in the node corpus. Every candidate has a retained base snapshot.

[run.json](run.json) and [registration](config/registration.json) bind exact source,
inputs, policies and task order before corpus inference. One initial judge and at
most two repair/rejudge rounds: at most 24,060 requests, four workers, 16,384 output
tokens including native reasoning, 131,072 context, 1,200 seconds per request and
72 hours controller time. Temperature 0.1, LOW thinking, no explicit RNG seed.
No automatic request retries. Whole evidence over context is a technical refusal.

The initial judge checks disclosure, issue/test alignment, reference consistency
and preserved requirements. Each repair preserves the production patch and original
observable specification. Fresh rejudging receives source versions, without the
previous verdict or repair rationale. Passing all four checks exports a semantic
candidate. Failed/uncertain semantics, unavailable repairs and technical failures
remain separate. Existing tests may cover logically implied edges and compatibility;
repair cannot simply erase intended regressions to obtain approval.

Changed tests are exact replacements in retained post-patch test files, converted
to a base-applicable diff. Their old transition labels remain provenance but are
removed from derived exports. No repository code executes in this stage. Revised
tests require later NativeSandbox execution before executable-task qualification.
No trajectories, model training, evaluation-pool access or historical promotion.

## Technical validation and limitations

Mac checks: 3,441 passed, three skipped; Ruff, formatting, typing and split checks.
New official CPU controls bind parsing, citations, repairs, exports and raw costs.
Installed serving grammar controls test both JSON schemas. New live synthetic
controls passed unchanged acceptance and issue+test repair followed by rejudging.
The initial live revisions failed citation binding; their answers/costs are retained.
The first full registration helper failed before job creation because Unicode line
separators were treated as JSONL record boundaries. The revised reader passes all
4,812 frozen records. These failures did not launch or retry corpus inference.

Source-v4 contains the exact inherited runtime and declared curation modules;
node maintained checkout is unchanged. The serving model uses GPUs 4-7 only.
Strict source binding does not prove every judge statement or universally detect
near duplicates. No claim of clean pretraining provenance or runtime success.

## Results

Launched once at 2026-10-26T12:59:11.569833Z on stage-h200-node2. Controller
PID 3927988/startticks 58898618 runs official Python 3.12.15 from frozen source-v4.
Server identity, GPU scope, health and model root were verified before calls.
Initial finite observation: one original accepted and one technical citation refusal;
this is not a final corpus yield. Partial/final counts belong in metrics.
The node output is `.runtime/diagnostics/task-curation/20261026/corpus-v1/curation-v1/outputs`.
Each result keeps original/version hashes, repair flags, edits, full judgments,
provider journals and all known/unknown/uncosted usage. Compare initial passes and
repair rescues using the entire 4,812-task denominator. Inspect completed artifacts
before drawing yield, semantic quality or future training conclusions.
