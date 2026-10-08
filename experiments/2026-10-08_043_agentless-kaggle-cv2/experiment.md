# 2026-10-08_043_agentless-kaggle-cv2

Hypothesis: Measure the declared Kaggle port of agentless on exact external317 with shared batched Gemma inference.

Parent: 2026-10-08_015_agentless-agentless-context-v1-native. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Infrastructure continuation is recorded in [metrics.json](metrics.json). Completed outcomes were retained; only attempts without final observations were resumed. Interrupted attempts qualify end-to-end research timing.

Complete result: 16/317 PASS (5.05%); 297 timeouts. Full denominator includes every task. Execution-host artifacts/failure_analysis.json contains all 317 observed traces and heuristic signals. Timing has missing usage and interrupted infrastructure attempts; real L4 qualification remains pending. One unseeded development replicate does not establish a significant gain.

Failure inspection: Localization consumed most observed actions on timeout cases: the files role used 6582 actions, locations 486, repair 174 and validation only 3. Some localization roles edited files through the shell. The recovery candidate makes the query-planning role tool-free and ends it in one response, then combines file/function inspection, repair and validation in one agent.

Timeout trace signals: 141 cases without a detected edit, 402 compaction calls and 1307 repeated actions. These are heuristic observations, not causal proof or exclusions from the 317-task denominator.
