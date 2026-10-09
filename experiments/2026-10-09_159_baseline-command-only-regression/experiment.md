# 2026-10-09_159_baseline-command-only-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_071_baseline-recovery-v1-kaggle-cv2. One unseeded replicate on 40 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 40 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 40 selected development cases: **4/40 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_158_baseline-control240-regression, 3 tasks gained PASS and 4 lost PASS; net -1. Mean fitted phase1 cost was 250.9 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **reject**. No positive matched diagnostic net improvement.

## Execution review

Observed context errors: 0; verifier test-patch conflicts: 0. These outcomes stay in the denominator. See [the trace audit](artifacts/trace_audit.json). Removing duplicated root issue context prevented the initial DVC overflow in command-only descendants; an unresolved DVC timeout remains an unresolved task.

The stock skill executor retained H200 wall-clock timing while the agent session used fitted L4 time. Earlier guarded-policy comparisons were therefore affected by two clock treatments during batched research serving. These raw outcomes are preserved; new controls and descendants use a registered common clock correction before policy selection. See [the clock evidence](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection) and the [active validation protocol](../../skills/gemma4-developer-agent/validation.md). No real L4 qualification is claimed.

## Lost-success review

All lost PASS cases were manually reviewed in the [retention artifact](artifacts/retention_review.json), with both trace hashes. These observations motivate general behavior changes; they do not establish their causal benefit.

- x_MahjongRepository__mahjong-62: The agent corrects the converter import, reproduces the numerical wrong result and explicitly identifies the bitmask-clear defect, but reaches the next model deadline before changing source. Follow-up: Inspect the named API first and apply the evidenced bitmask repair before another reproduction.

- x_delgan__loguru-1451: The insertion anchor compares stripped source with an indented signature. A negative insertion index puts the new method inside the queue-writer else branch, producing IndentationError. Multiple shell-quoting attempts precede the invalid write. Follow-up: Use the actual observed insertion range, reject invalid Python atomically and keep embedded examples in quoted source.

- x_jelmer__dulwich-1699: The system override remains nested beneath the existing NOSYSTEM guard. Separate replacement-path checks pass but acceptance rejects their combined use. Follow-up: Verify interacting controls through the consuming configuration stack. The issue does not spell out this precedence.

- x_pyomo__pyomo-3541: The patch catches overflow from expression evaluation, but residual squaring still raises OverflowError on the original line-search input. Follow-up: Rerun the exact numerical scenario and follow the traceback through the complete predicate.

## Gained-success review

The [success artifact](artifacts/gained_success_review.json) records every gained PASS with its trace hash and fitted cost. These are mechanisms to retain in a new matched comparison, not a claim of general superiority.

- x_BrianPugh__cyclopts-633: The accepted patch removes duplicate union-derived negative flags. Different implementations passed this replicate; acceptance on these tasks is evidence for the measured repair, not complete API equivalence.

- x_astanin__python-tabulate-362: The repair changes the actual wrapping conversion to str(cell), covering values for which inferred-type construction is invalid. It fixes the consuming transformation rather than a generic None check.

- x_kedro-org__kedro-4540: The accepted patch combines generated cells and routes supported notebook environments through set_next_input, updating the consuming call and helper coherently. Actual applied newline bytes are valid.
