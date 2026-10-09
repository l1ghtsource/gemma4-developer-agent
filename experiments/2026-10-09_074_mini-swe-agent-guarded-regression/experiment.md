# 2026-10-09_074_mini-swe-agent-guarded-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_064_mini-swe-agent-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: planned.

## Regression results

Completed all 40 selected development cases: **2/40 PASS**. This is a diagnostic cohort, not the external317 score. Against `2026-10-09_072_mini-swe-agent-control240-regression`, 2 tasks gained PASS and 3 lost PASS; net -1. Mean fitted phase1 cost was 245.4 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves task IDs, all failures, repository macro difference and the descriptive cluster-bootstrap interval. Model RNG is not paired and this cohort is adaptively selected.

Decision: **reject**. Guarded v1 has a confirmed sandbox scratch-path defect. Preserve the measurements as defect diagnostics; its source package cannot be promoted.

The portable /tmp path was recreated across separate commands by the isolate backend. A corrected persistent TMPDIR/virtual-path implementation is tested under a new frozen package; this run is not rewritten.
