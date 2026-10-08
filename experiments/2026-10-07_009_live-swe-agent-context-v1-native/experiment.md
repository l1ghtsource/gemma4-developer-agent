# 2026-10-07_009_live-swe-agent-context-v1-native — native live-swe-agent

Complete original live-SWE configuration on native mini v1.17.2, including tool creation and observation reminders. Source: [https://github.com/OpenAutoCoder/live-swe-agent](https://github.com/OpenAutoCoder/live-swe-agent), commit `8d7dd8634580d1e09320b4c27d70380bc9ae74a8`.

Complete upstream source, original configuration, connector changes, model, environment and wrapper hashes are frozen before inference. The declared context-v1 API view bounds observations and evicts complete old action groups; original prompts, tools, parser and full native traces remain. The official local task setup and verifier remain unchanged.

Declared substitutions:

- Gemma model and local OpenAI-compatible endpoint replace the example model/provider
- Native Docker execution attaches to the official prepared task container instead of creating a SWE-bench image
- /testbed is a symlink to /workspace; upstream prompt text is unchanged
- Missing local Gemma dollar prices ignored using the upstream supported cost_tracking option
- Only the issue problem_statement reaches the solver, matching native SWE-bench task input
- 32k server context and 12-hour batch phase-one cap; original native step/command limits retained
- mini v1.17.2 is pinned for the original live-SWE v1 configuration ABI; the authors do not pin a backend version
- Declared context-v1 improvement: exact server chat-template token counting, bounded API observations, and oldest complete action-group eviction; full native traces retained
- Explicit 8192 output tokens and 4096 thinking tokens reserve space within 32768; original temperature/top_p and parser are retained

The native recipe retains its sampling, step and command limits. Missing local dollar costs cannot enforce provider dollar caps. A 32k server context and 12-hour phase-one batch cap apply; there is no added five-minute per-task cap. Costs differ from the previous baseline, so this is a full-system measurement without an equal-budget component claim.

All dev75 observations are required for a complete result. Selection/final are excluded. L4 replay, 120-task timing and deployability under the competition ADK remain separate pending gates.

Completed all dev75 observations: 40/75 PASS (53.33%), including 34/59 on the
frozen healthy mask (57.63%). Major-repository macro resolve rate is 49.42%.
Outcomes are 40 pass, 32 fail, two agent_error and one no_patch, with no observed
env_error. Compared with native live-SWE exp004, the complete count increases
from 30 to 40; this bundled context/output/thinking change does not isolate a
component effect.

Against no-LoRA exp001, the observed difference is +2 solves: 40/75 versus 38/75,
and 34/59 versus 33/59 on the same healthy mask. Task alignment has six live-only
solves and four baseline-only solves; the two-sided exact McNemar probability is
0.75390625. This single unseeded full-system comparison does not establish a
reliable quality gain, and its task/recipe budgets differ.

Setup plus agent time sums to 21937.59 seconds (6.09 hours) on H200, compared with
12696.69 seconds (3.53 hours) for exp001. Mean/p95/max agent time is
284.49/773.74/2995.59 seconds. Batch phase-one time including startup is 22030.88
seconds. These native H200 measurements do not establish 120-task compliance
on four L4s. Retain the candidate for measured cost comparisons and repeatability
checks; ADK portability, L4 replay and external transfer remain pending.

Generated aggregates and the measured observations are in metrics.json and
per_task.jsonl. Selection and final model evaluation were not used.
