# 2026-10-08_045_opencode-kaggle-cv2

Hypothesis: Measure the declared Kaggle port of opencode on exact external317 with shared batched Gemma inference.

Parent: 2026-10-08_016_opencode-provider-budget-v1-native. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'max_time_minutes': 4.5, 'max_tool_calls': 45, 'max_turns': 80, 'timeout_seconds': 300}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

Infrastructure continuation is recorded in [metrics.json](metrics.json). Completed outcomes were retained; only attempts without final observations were resumed. Interrupted attempts qualify end-to-end research timing.

Complete result: 88/317 PASS (27.76%); 188 timeouts. Full denominator includes every task. Execution-host artifacts/failure_analysis.json contains all 317 observed traces and heuristic signals. Timing has missing usage and interrupted infrastructure attempts; real L4 qualification remains pending. One unseeded development replicate does not establish a significant gain.

Failure inspection: The strongest original port still repeats reads and edits/tests beyond the reported implementation change. A matched failure removed postponed annotations in one component without fixing the responsible shared type-resolution behavior. The recovery candidate keeps conventions and edge-case review, compresses instructions and prevents scaffolding/post-submit loops.

Timeout trace signals: 38 cases without a detected edit, 346 compaction calls and 408 repeated actions. These are heuristic observations, not causal proof or exclusions from the 317-task denominator.
