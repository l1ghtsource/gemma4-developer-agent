# Gemma 4 Developer Agent — implementation plan

Reviewed 2026-10-06. User order is fixed: **strong harness → strong prompts/skills →
executable GitHub tasks → verified teacher trajectories → Gemma training**.
Early small SFT is disabled. Choose methods by execution results under the competition
budgets and the frozen validation protocol.

The [main skill](../../skills/gemma4-developer-agent/SKILL.md) is the operational entry.
Canonical definitions: [cv_v1](../../skills/gemma4-developer-agent/validation.md),
[experiment_v2](../../skills/gemma4-developer-agent/experiments.md),
[research registry](../../skills/gemma4-developer-agent/reference.md),
[ready data tools](../../skills/gemma4-developer-agent/data-tools.md).
This is the single maintained research plan. Update it in place; keep current source
data and actual experiment evidence, without superseded research copies.

## Actual data and competition contract

| Observed fact | Consequence |
|---|---|
| 129 tasks: FastAPI67/Rich48/Requests13/HTTPX1 | Small skewed corpus; four shared-prompt folds cannot establish private transfer |
| Two same-repo/base-commit pairs | Keep these components together in splitting |
| 127 graphs, symmetric calls edges, no async root nodes | Lexical-first navigation; graphs optional and incomplete |
| Symbol-conditioned search_similar_code | Exact-symbol probes, not issue-query neural retrieval |
| Embedding assets present, quality unmeasured | Measure actual retrieval before adoption; no invented collapse statistics |
| Legacy forum exports omitted many bodies | Use the full direct-API snapshot and its completeness manifest |
| No measured agent baseline or training result | All method gains remain hypotheses |
| Scoring packages are a separate wheelhouse, pinned v28 acquired | Serving/model behavior remains an execution gate |
| Hidden private tasks use other non-public repos | External repo-disjoint executable validation is mandatory |

The table records observations from local task metadata and graph/embedding assets.
The frozen [split manifest](../../experiments/_splits/cv_v1/manifest.json) records
task counts and the dataset hash; `make split-check` verifies
the dataset and ID assignments. Dataset SHA256:
`e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6`.
The registered all129 gold/base environment audits use a closed evaluator for
selection/final and publish aggregates only. No final solver traces or solutions
enter tuning; environment access qualifies the local final.

Every scored agent/subagent uses `gemma-4-31b-it-qat-w4a16-ct`.
Submission has a root declarative agent.yaml and is <3 GiB unpacked; LoRA rank≤128.
Stage1 is sequential: **12h across approximately 120 total public+private tasks**,
including setup, excluding patch validation. Mean six minutes/task already fills
12h before startup/reserve. Budget tail, overhead and reserve must be measured.
[Rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules),
[budget](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743964),
[partition clarification](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744258).

Offline distillation is conditional on external licenses/provider terms and competition
rules. The organizer reported LoRA wipe fixed from wheelhouse v23; retain an exact-pin
sentinel rather than treating stale reports as a continuing blocker.
[Distillation answer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742807),
[LoRA update](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743508).

## Validation is concrete and frozen

Active **cv_v1** has dev75/selection27/final27; smoke13 within dev. Actual frozen
IDs/hashes are in [the split manifest](../../experiments/_splits/cv_v1/manifest.json).
Whole repo+base_commit groups are assigned temporally within repos; singleton HTTPX
is diagnostic-only. Unused original placeholders were removed and the real split
renamed without resampling or changing any ID checksum.
`make split-check` verifies this.

Dev exposes full diagnostic feedback offline. Selection supports a limited preregistered
candidate/checkpoint choice using aggregates; repeated feedback is adaptive.
Final remains closed throughout development, including all training checkpoint
sweeps. One paired baseline/finalist batch follows full freeze. There is no final check
at A→B→C transitions or after each SFT/RL stage. Tuning after access exposes final.
Unknown historical label exposure must be recorded, not erased by renaming.
The current log records incidental public discussion metadata for one final ID; no
gold solution, actual hidden filename or evaluator/model result was inspected during
that discussion review. The user subsequently authorized all129 gold/base environment
audits, registered in the access log before execution. Their held-out raw outputs stay
in `.runtime/closed-health`, outside published dev evidence and tuning/training inputs.
This is environmental feedback, not a final model audit; blindness remains qualified. Keep
all 27 IDs and qualify local-final information isolation. External_blind must provide
independent final confirmation. Optimizers receive whitelisted development artifacts,
not the full raw forum archive or repository checkout.

External development/train, external_selection and external_blind repo/fork/component
pools must be created before teacher/train use. This set is **not built**. During A+B,
a small environment/mining pilot builds validation without mass teacher rollouts.
Public SWE-bench provides diagnostic controls with a contamination caveat.
Ordinary shared-prompt repeated LORO is removed; a genuine nested version repeats
the whole search pipeline independently without each outer repository.

Primary score = solved/all planned task×seed, including environment failures.
Healthy-only uses the same frozen pre-run mask. Report paired solved deltas, per-repo,
grouped uncertainty, seeds inside task/base clusters, and time/error/recovery metrics.
One extra solve among 27 is about 3.7 percentage points, not alone a robust improvement.

## A — Harness optimization, without training

First deliverable: exact-runtime stripped official baseline, gold-patch health,
tool/seed/thinking/timeout/context/patch-survival probes and L4 profile.
No baseline package has been evaluated yet. Document checks do not substitute for it.

Reproduce relevant mechanisms from mini-SWE, SWE-agent ACI, Agentless, live-SWE,
OpenHands, Qwen Code/OpenCode, RepoGraph and Repoformer. Adapt them to common supported
competition tools and budgets before comparison. Rich frameworks may generate offline
teacher data; they do not replace the scored ADK runtime. Do not assume generic
callbacks/parallel calls/custom services are available.

Matrix: thin versus staged loop; lexical versus symbol/graph retrieval; targeted tests;
edit/diff guards; conditional analyzer; context policy; sequential critic/repair and
recovery/patch preservation. Each method records source+pin+compatibility, reproduction,
improvement, component ablation and keep/reject/pending evidence.
[Optimization matrix](../../skills/gemma4-developer-agent/optimization.md).

Retrieval is issue entities→rg/source/tests→optional exact symbol lookup→bounded
graph expansion→causal reproducer. Async, dynamic and self-method code retain lexical
fallback. Removed uncalibrated semantic fusion; an empty lookup does not imply missing
code. Optional BM25/AST scripts need runtime/size/time evidence and base-only assets.

Recovery is **P0 research**: repeated actions, wrong-turn rollback, invalid tools,
empty graphs, failed tests, overflow, budget exit and patch survival. Its local
frequency/value is not measured. Compare prompt compliance against enforceable skills.
submit_patch is terminal, not a checkpoint; saved diffs require survival testing.

## B — Prompt and skill optimization, without training

Freeze the harness during isolated prompt tests: official/open policies, short versus
structured root/analyzer prompts, tool examples, reasoning/thinking/sampling controls,
skill compression and recovery rules. Then allow joint search and interaction ablations.

[GEPA](https://github.com/gepa-ai/gepa) and
[MIPROv2](https://dspy.ai/api/optimizers/MIPROv2/) are iterative optimizer candidates.
[gskill](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/)
combines SWE-smith and GEPA for learned skills.
[CASD](https://arxiv.org/abs/2609.26261) offers static corpus-scale trace reflection;
its published benchmarks are non-SWE and need a local test. All see development
data only. Log full search/reflection/rollout budgets, ancestry and rejected candidates.
Optimize execution solve/time under caps, not patch similarity or judge impressions.

A+B gate: paired multi-seed selection solve or Pareto win, external repository transfer,
valid ADK package and sequential L4 replay with reserve. Select from the measured
comparison matrix and freeze the chosen tools/prompts before mass teacher collection;
final stays closed.

## C — GitHub tasks and top-model trajectories

Match the public organizer contract: historical repo/base, issue/PR text before
solution disclosure, separate withheld production fix/tests, reproducible environment,
functional base FAIL→gold PASS plus required regression tests. The private crawler
is unknown; do not claim access to private hidden repos or exact internal reproduction.

Reuse released components before building missing pieces: SWE-bench collectors,
SWE-rebench-V2 annotation/Docker/eval tools, OpenSWE/daVinci-Env environment synthesis,
SWE-Factory's collector/builder, SWE-Next's reusable-environment PR pipeline,
SWE-Gym/R2E-Gym controls and SWE-smith synthetic generation. DataTrove, NeMo
Curator/Data Designer, Data-Juicer, distilabel, Tree-sitter and diff parsing cover complementary stages.
[Tool catalog](../../skills/gemma4-developer-agent/data-tools.md).
A ready dataset, builder, paper and complete crawler have different availability.

Pilot diverse Python families, measure acceptance funnel/build/verification cost, then
scale competition-compatible tasks. Protected-file resets and Python/tools can make a
historically native task unsuitable for this competition. Split repo/fork/components
before mining/training; quarantine leakage/flakes and audit licenses. Base-only retrieval
assets and separate solver/evaluator mounts are mandatory.
[Detailed contracts](../../skills/gemma4-developer-agent/mining.md).

Teachers: [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), GLM-5.3-Flash,
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Qwen3-Coder/Next, and justified
additional exact checkpoints. Official GLM metadata lists 744B-A40B FP8 and
Flash320B-A18B; GLM-5.3 has a
[custom license](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE).
[Official release repository](https://github.com/zai-org/GLM-5).

Choose teachers by same-task pass@1, accepted successes/hour, recovery coverage and
student-context feasibility. No fixed mix or assumption that largest always wins.
Measure H200 topology/TP/KV/throughput; provider API rights are separate from weight
licenses. Adapt frozen A+B tools/prompts to teacher templates and record differences.
A richer scaffold is a separate ablation with projected actions re-executed.

Retain actual observable actions/results and provenance, both successes and failures.
Long teacher reasoning is not automatically a useful student target. Correct prefixes
in failed episodes remain useful. Recovery data includes student-produced mistake
states with verified continuations; no whole-trajectory negative label from an env error.

## D — Gemma post-training, only after C

Export/lineage/template/masking/parity gate first, then verified action/skill/trajectory
SFT baseline. Compare rejection sampling/iterative SFT, DPO/KTO, student-on-policy
distillation/recovery and outcome RL. No compulsory SFT→DPO→KTO→RL chain.
Framework and float/NF4→QAT LoRA compatibility are engineering work, not assumed.

Preserve Kimi-Dev, SWE-Master, DeepSWE, SWE-Gym, SWE-RL, Self-Play, SWE-World/Universe
and Qwen training mechanisms; add current recovery/process/sampling branches:

| 2026 work | Purpose | Boundary |
|---|---|---|
| [PivotOPD](https://arxiv.org/abs/2609.40285) | Pivotal-error prevention and recovery | Exact KL needs distributions; author gain is not a Gemma result |
| [Privileged Self-Practice](https://arxiv.org/abs/2609.29051) | Privileged hints in sampler, ordinary GRPO | Compare naive imitation; hints absent at inference |
| [SWE-MILE](https://arxiv.org/abs/2609.32631) | Milestone credit with shadow verification | Training-only isolated probes, no hidden tests at inference |
| [One-to-More/More-to-One](https://arxiv.org/abs/2609.23377) | Expert progress and single-student consolidation | Category regressions, export and cost controls |
| [Hindsight Hint Distillation](https://arxiv.org/abs/2605.11556) | Scaffolded failed-rollout repair | Compare with PSP; method-specific evidence |
| [Socratic-SWE](https://arxiv.org/abs/2606.07412) | Trace-derived skills/curriculum | Executable quality and independent repo evaluation |

GRPO, RLOO/PPO, DAPO and GSPO remain controlled outcome-RL alternatives. Surrogates
and shaping never replace the real verifier. Train only after the user's gates;
checkpoint selection always uses selection/external_selection.
[Training contracts and stop rules](../../skills/gemma4-developer-agent/training.md).

## Resources, schedule and decision gates

8×H200 is intended infrastructure, not measured capacity. Record topology, usable
memory/KV, tokens/s, accepted tasks/hour, environment queue and storage. H200 training
speed does not prove L4 scoring fit. Every branch has a registered cost/time stop rule.

| Window from October 4 | Deliverable |
|---|---|
| Initial work | Exact-kit baseline/health/probes, cv_v1 checks and L4 profiling |
| A+B | Method reproductions, recovery, external validation and configuration freeze |
| After A+B | Verified GitHub pilot→scale, matched teacher bake-off→trajectories |
| After C | Compatible SFT baseline, selected training branches and external selection |
| Before deadline | Freeze shortlist, one final audit, sequential replay and packaged artifact |

Gates determine progress, not a promise to train every algorithm by a calendar date.
Keep the best validated prompt-only/SFT configuration if a branch misses its stop rule.
Do not sacrifice final integrity or change denominators to make progress look better.

Competition deadlines: December 2 23:59 UTC = December 3 02:59 Moscow;
paper November 12 23:59 UTC = November 13 02:59 Moscow;
entry/team November 25 23:59 UTC = November 26 02:59 Moscow.
Recheck official pages before submission.

## Current completion status

Completed: active English plan/skill/contracts, frozen cv_v1 IDs/checksums,
experiment schema/template, corrected retrieval, recovery priority, ready-tool catalog,
dated method registry and reproducible discussion downloader. Discussion coverage is
established only by the [snapshot manifest](../discussions_snapshot/2026-10-04/manifest.json).

Linux preparation on stage-h200-node2: project-owned Python 3.13/uv tooling,
offline wheelhouse v28 serving/evaluator environment on Python 3.12, and a pinned
offline Docker sandbox are installed. The initial readiness probes
passed native imports, the Gemma4 SupportsLoRA interface, official sample compilation
and Docker tools. One declared XGrammar/Transformers metadata exception remains;
telemetry dependency adjustments and exact pins are in [startup.md](../../skills/gemma4-developer-agent/startup.md).
This is infrastructure evidence, not model loading, adapter-effect or solve evidence.

CPU-only official gold/base verification is implemented and registered. Stock dev
health was 23/75 gold PASS; dependency/source-path/base-version corrections reached
67/75 on Python 3.13. The completed Python 3.12.15 audit reached **114/129 gold PASS**
(dev69/75, selection26/27, final19/27), with **92/129** strict functional FAIL-to-PASS.
The dev75 mask was recovered with its original SHA256 after technical run folders
were removed; no tests were rerun. Its environment and recovery provenance are bound
by [runtime/dev_health.json](../../runtime/dev_health.json). The original audit
registration/summary are unavailable; the aggregate counts remain historical.
Details are in [startup.md](../../skills/gemma4-developer-agent/startup.md). Public gold health is not
a model solve score. Keep known incompatible cases in the primary denominator.

The [local GitHub pipeline](../../src/gemma4_agent/data_pipeline/README.md) now has
a CPU pilot: 120 listed PRs, 16 normalized candidates, five executed, four execution
PASS and three reviewed exported tasks. Two repo families are represented; Lark's
test submodule remains unsupported. Repository/owner pools were frozen, with no
selection/blind issue or verifier access. This is technical construction evidence,
not a measured model gain or a completed external validation set. Broad Python
repository discovery, owner-disjoint pools, resumable PR indexing and bounded
historical normalization are implemented. A persistent CPU crawl is running under
`data/pipelines/github-scale-v1`; its live reports distinguish candidate counts from
execution acceptance. New environment profiles, benchmark/component audits and
mass teacher trajectories remain separate gates.

Not completed: agent execution, baseline solve scores, broad external executable
validation, mined training corpus, teacher trajectories, training and submissions.
The full server-side model copy matches the original Kaggle download hashes.
The 2026-10-06 sample probe stopped before inference with CUDA error 802; the matching
Fabric Manager service was failed and GPU 7 fabric initialization was incomplete.
No system services were changed. Per user direction, GPU work is stopped while the
Mac controller develops the data pipeline. After node CUDA recovery, run the official
sample compatibility check under `.runtime/diagnostics/`, then register the stripped
baseline. Tool/runtime probes are technical checks,
not research experiments.
Documented policy and infrastructure are not measured solve gains.
