# 2026-10-08_063_baseline-recovery-v1-kaggle-cv2

Hypothesis: Measure repeat variation of the unchanged sub1 control.

Parent: 2026-10-08_047_baseline-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'timeout_seconds': 300, 'max_tool_calls': 45, 'max_time_minutes': 4.5, 'max_turns': 80}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: running.

Status: aborted after a shared serving stall. All four vLLM API MainThreads were observed in the Gemma4 array parser while GPU utilization was zero and the HTTP health/metrics routes were unavailable. Preserve all completed outcomes, including failures/timeouts, and interrupted artifacts. These partial results are infrastructure-contaminated and cannot establish a fair solver improvement. Serving stack evidence is retained on the evaluation host in .runtime/diagnostics/serving-stall/20261008T200611; the stop record is .runtime/diagnostics/kaggle-pool/20261008T181640/serving_stall.json. Corrected serving inputs require a new registration; this series is not resumed.
