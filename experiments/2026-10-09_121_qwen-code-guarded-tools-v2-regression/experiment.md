# 2026-10-09_121_qwen-code-guarded-tools-v2-regression

Hypothesis: Recover observed error classes while retaining successful repairs within a conservative deployment budget.

Parent: 2026-10-08_070_qwen-code-recovery-v1-kaggle-cv2. One unseeded replicate on 20 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: targeted_regression, 20 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

## Regression results

Completed all 20 selected development cases: **4/20 PASS**. This is a diagnostic cohort, not the external317 score. Against 2026-10-09_120_qwen-code-control240-regression, 4 tasks gained PASS and 2 lost PASS; net +2. Mean fitted phase1 cost was 244.5 seconds; complete provider usage: true. The [paired artifact](artifacts/paired_regression.json) preserves every gain/loss and the original denominator. Model RNG is not paired.

Decision: **inconclusive**. Positive diagnostic net difference with successful-case losses; retention review required.

## Tool and execution review

Across the complete 20-case diagnostic cohort, 11 traces contain a detected source edit, 18 contain a malformed skill/script dispatch, 8 contain an exact-edit mismatch and 7 contain the stock skill executor message Execution time budget exceeded. These heuristic signals overlap and do not change scored outcomes. See [trace_audit.json](artifacts/trace_audit.json).

Skill deadline refusals are distinct from malformed dispatch and applied semantic regressions. The stock execution behavior was retained; see [the executor clock inspection](../2026-10-09_121_qwen-code-guarded-tools-v2-regression/experiment.md#executor-clock-inspection).

## Executor clock inspection

The pinned stock SDK initializes the skill executor from context.task_start_time, including preparation, and then checks real perf_counter elapsed time. The separately paced agent-session timer excludes setup and replaces measured model latency with fitted L4 time. For cibuildwheel-2541 in this run, skill execution was already refused while get_status reported 228.81 seconds used and 11.19 seconds remaining. Actual H200 phase1 took 280.98 seconds; fitted phase1 cost was 245.77 seconds. [The evidence](artifacts/skill_executor_clock.json) pins the SDK source and trace hashes.

This reveals different clock origins and model-latency treatment, not proof of a semantic patch failure. The SDK executor deadline was retained. Command-only descendants bypass this skill-execution path as part of their declared tool-route change. Production phase timing and serving-parser versions are unavailable, so this mechanism does not explain the aggregate exp045 Kaggle duration by itself.

## Research clock correction

A cross-method review of 77 complete cases with an observed skill deadline refusal aligned provider responses with recorded model costs. In 64 cases, final fitted phase1 cost minus subsequent fitted model costs was already below 240 seconds at the first refusal. Subsequent non-model time is nonnegative, so this is an upper bound on fitted phase1 cost at that refusal, including setup. The [clock evidence](artifacts/skill_executor_clock.json) retains the trace hashes and every inspected case. These comparisons therefore cannot isolate guarded-policy quality under L4 pacing. Original scored outcomes remain unchanged.

The next common research protocol substitutes model latency inside the SDK executor module clock as well as the agent clock. It retains the setup-inclusive origin, real setup/command duration and command timeout. An installed-SDK deterministic probe preserved the original source bytes, admitted a command after 400 simulated H200 seconds became 3.635 fitted model seconds, retained 17 seconds of setup, clamped a near-deadline command to four seconds and refused execution after the virtual deadline. This is a timing correctness check, not measured L4 deployment evidence. New controls and descendants require fresh actual model/tool probes under the same correction.
