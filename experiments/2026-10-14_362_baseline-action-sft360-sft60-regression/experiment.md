# 2026-10-14_362_baseline-action-sft360-sft60-regression

Hypothesis: Compare one epoch old action-SFT with contemporaneous exact no-LoRA w4 control.

Parent: 2026-10-10_331_baseline-control360-cv2. One unseeded replicate on 60 registered cv_v2 development tasks. No native-equivalence or blind-validation claim.

Development cohort: sft_quick_comparison, 60 tasks. Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json. A selected regression cohort is diagnostic development evidence, not the complete external317 score.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 6.0, 'max_tool_calls': 40, 'max_turns': 60, 'timeout_seconds': 60}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done. Both arms completed the same60 IDs; all failures and timeouts remain in the denominator. Control361 solved22/60; trained362 solved12/60, with2 gains and12 losses. The trained adapter is rejected. Complete comparison and behavior diagnosis are recorded in the linked training experiment360 and node artifacts. One trained context-overflow case has unknown usage; its lower fitted mean does not establish runtime qualification.
