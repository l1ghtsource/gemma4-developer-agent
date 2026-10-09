# 2026-10-09_146_live-swe-agent-control240-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-09_075_live-swe-agent-control240-regression. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **6/40 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_146_live-swe-agent-control240-regression, 0 tasks gained PASS and 0 lost PASS; net +0. Mean fitted phase1 cost was 240.3 seconds; complete provider usage: false. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **baseline**. Contemporaneous unchanged-policy control.

## Execution review

Observed context errors: 1; verifier test-patch conflicts: 3. These outcomes stay in the denominator. See [the trace audit](artifacts/trace_audit.json). Removing duplicated root issue context prevented the initial DVC overflow in command-only descendants; an unresolved DVC timeout remains an unresolved task.

The stock skill executor retained H200 wall-clock timing while the agent session used fitted L4 time. Earlier guarded-policy comparisons were therefore affected by two clock treatments during batched research serving. These raw outcomes are preserved; new controls and descendants use a registered common clock correction before policy selection. See [the clock evidence](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection) and the [active validation protocol](../../skills/gemma4-developer-agent/validation.md). No real L4 qualification is claimed.
