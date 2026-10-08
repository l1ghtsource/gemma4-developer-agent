# 2026-10-08_033_live-swe-agent-kaggle-cv2

Hypothesis: Measure the declared Kaggle port of live-swe-agent on exact external317 with shared batched Gemma inference.

Parent: 2026-10-07_009_live-swe-agent-context-v1-native. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: planned.

Stopped after full-context 32-worker load exposed duplicate in-flight requests and queue growth. The short decode profile did not establish actual task throughput. Retain partial outcomes as inconclusive; successor uses direct cancellable HTTP observation and 12 workers per GPU.
