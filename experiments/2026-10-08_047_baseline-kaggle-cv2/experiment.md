# 2026-10-08_047_baseline-kaggle-cv2

Hypothesis: Measure Andrey's pinned, unchanged no-LoRA sub1 package on exact external317 with shared batched Gemma inference.

Parent: 2026-10-06_001_no-lora-sample. One unseeded replicate on the exact 317 cv_v2 development tasks. No native-equivalence or blind-validation claim.

The evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.

Substitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.

Task/tool/turn budgets: {'timeout_seconds': 300, 'max_tool_calls': 45, 'max_time_minutes': 4.5, 'max_turns': 80}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.

Status: done.

An early task-matched audit found 0/17 PASS in Andrey's calib-hlv2-sub1 on the same initial completed baseline tasks, despite 85/317 PASS over its full cv_v2 set. Four other historical sub1 runs solved only 1–2 of these 17 tasks. Repeated attempts across methods are not independent task observations; this early slice could not estimate full-set quality.

The audit found matching task/solver bytes, L4 fit accounting, saved patches and effective HTTP sampling in completed baseline observations. Core SDK runner/config/model source hashes match. LiteLLM/OpenAI versions differ; a synthetic request, tool-call and usage comparison matched, which does not establish complete runtime equivalence. Andrey has since updated backend portability/isolation; this run retains its registered source. Technical evidence is retained in .runtime/diagnostics/baseline-parity/20261008/report.json, SHA-256 57b467171e4a1a10b72863f9e83ecde85e7de2ca127aebe419de158744b199cf.

Infrastructure continuation is recorded in [metrics.json](metrics.json). Completed outcomes were retained; only attempts without final observations were resumed. Interrupted attempts qualify end-to-end research timing.

Complete result: 84/317 PASS (26.50%); 198 timeouts. Full denominator includes every task. Execution-host artifacts/failure_analysis.json contains all 317 observed traces and heuristic signals. Timing has missing usage and interrupted infrastructure attempts; real L4 qualification remains pending. One unseeded development replicate does not establish a significant gain.

Failure inspection: The unchanged control also exhibits repeated scratch checks and post-submit file-count investigation. It is repeated without modifying its solver files or generation configuration, so the new series can distinguish candidate improvements from unseeded run variation.

Timeout trace signals: 17 cases without a detected edit, 285 compaction calls and 455 repeated actions. These are heuristic observations, not causal proof or exclusions from the 317-task denominator.

Andrey review: b-verraco-t1/t2/t3 measured 55/49/52 PASS on the same 159 development IDs where this control measured 41 PASS. Those runs use 480 virtual seconds, 28 tools and a 240-second command limit, so the difference does not isolate policy quality. His readable w1 design defines 32 fractional-factorial candidates over thinking, precision, formatting, context, calls, exploration guard, hygiene and temperature; no w1 result was found during this inspection. Readable prompts encourage bounded source windows, early implementation, preserved harness files and immediate termination. Current backend hashes differ from this run; no backend bytes were replaced. Technical source hashes and manifests are in .runtime/diagnostics/andrey-review/20261008/report.json.
