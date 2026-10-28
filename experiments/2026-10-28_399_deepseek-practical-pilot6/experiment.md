# Practical two-review pilot on six original tasks

The user stopped397 and requested a simpler working verification/repair pipeline,
considering DeepSeek or GLM. Diagnostic398 completed three prior loop cases with
ordinary temperature1.0/top_p0.95 but retained pre-fix/post-fix confusion. This run
uses frozen source18 practical_review_v1: the same two reviews and at most two
repairs, explicit source-version context and complete root project metadata.
All checks, thinking LOW,65536 requested completion including reasoning,131072
context,16384 minimum headroom and1024 reserve remain. No retries or truncation.

Six deliberately selected, development-exposed original allowed tasks cover three
prior truncations, two false missing-context/new-API risks and a docs/runtime
mismatch control. See splits/task-ids.json. Gold reference remains excluded from
test review. Old judgments and derived candidates are not model inputs. This is a
bundle and an adaptive diagnostic, not a paired-RNG, equal-compute or population
comparison. Two workers, at most48 model calls; no full queue, native execution,
trajectories, training or automatic continuation to another experiment.

Before entry,3869 local tests passed (3 skipped), split and pre-commit checks passed.
The official Linux proof covers five full mocked routes; installed serving proof
checks identical schemas, three canonical decodes and actual context sizes. Live
controls used9 costed calls without technical failures. The first intended positive
omitted an explicit VERSION assertion and was correctly rejected; its failed
expectation remains. The separate corrected positive passed, and the vacuous test
was repaired and accepted by fresh reviews. All9 decoded answers and small source
contexts were read. These finite controls are not broad quality or execution proof.

Inspect every final outcome and repair after closure. Repeated truncation, newly
invalid repairs or confirmed false acceptance blocks broadening. Holds remain holds,
not bad-task labels. No full-scale clearance follows merely from this small run.
The original397 remains stopped. GLM has transport support but has not been compared.

Node job: .runtime/diagnostics/task-curation/20261026/corpus-v1/practical-pilot6-v1.
Status: entered once at2026-10-28T22:15:20.948342+00:00; owner1288044, controller1288045. Actual identities and initial source18 requests verified. No restart or current whole-cohort claim.
