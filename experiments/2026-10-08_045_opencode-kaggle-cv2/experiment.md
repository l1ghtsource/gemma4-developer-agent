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
# Deployment timing follow-up

On 2026-10-09 the user reported that this submission was still active on Kaggle after
13 hours. The production phase, per-task clocks and override environment are unavailable.
Overall UI duration can include phase-2 verification, which is outside the competition's
stage-1 budget; this report alone does not identify a stage-1 timeout or calibrate L4 latency.

The exact stored package requests 270 seconds per task, 45 counted tools, 80 turns,
300 seconds per command, 8192 output tokens and 4096 thinking tokens. Local completed
observations include phase-1 fitted costs up to 404.75 seconds. Session checks do not
guarantee that an already started generation completes before the nominal cap.
The local 120-task projection was 8.65 hours with incomplete usage and five interrupted
attempts excluded. It therefore cannot qualify actual deployment runtime. New candidates
must use bounded generation/commands, complete cost accounting and explicit reserve,
then replay on real L4 before claiming 12-hour compliance. No empirical latency multiplier
is inferred from the aggregate duration report.

The authenticated competition submissions UI was inspected read-only at
2026-10-09 10:22 UTC. The entry described as exp045 showed `Notebook Running`,
with upload time 2026-10-08 17:26:58 UTC and an elapsed display of 17 hours.
The detail view exposed no queue, stage-1 or stage-2 timing and no execution logs.
Uploaded-file byte parity was not established. This confirms the ongoing status,
but upload elapsed time is not a measured GPU execution clock. The timing fit
remains uncalibrated and this package is not runtime-qualified.
