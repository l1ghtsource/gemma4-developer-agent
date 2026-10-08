# 2026-10-08_056_mini-swe-agent-recovery-v1-kaggle-cv2

Hypothesis: Reduce observed exploration, summarization, test-edit and post-submit losses under the unchanged common budget.

Parent: 2026-10-08_040_mini-swe-agent-kaggle-cv2. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: running.

The shared repair-helper search/view/replace/review script passed direct execution through the pinned official RunSkillScriptTool and AdkSandboxCodeExecutor on a separate synthetic sandbox. Evidence: execution-host .runtime/diagnostics/repair-helper-dispatch/20261008/result.json. This technical fixture is not part of the 317-task solve score.

Status: aborted after a shared serving stall. All four vLLM API MainThreads were observed in the Gemma4 array parser while GPU utilization was zero and the HTTP health/metrics routes were unavailable. Preserve all completed outcomes, including failures/timeouts, and interrupted artifacts. These partial results are infrastructure-contaminated and cannot establish a fair solver improvement. Serving stack evidence is retained on the evaluation host in .runtime/diagnostics/serving-stall/20261008T200611; the stop record is .runtime/diagnostics/kaggle-pool/20261008T181640/serving_stall.json. Corrected serving inputs require a new registration; this series is not resumed.
