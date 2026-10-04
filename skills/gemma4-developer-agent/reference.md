# Research registry — sources and applicability, 2026-10-04

Primary sources define a research queue, not a cross-benchmark ranking. Phase order:
[SKILL.md](SKILL.md); validation: [cv_v1](validation.md). Listed methods are candidates,
not locally reproduced wins. Paper pass@k/TTS scores cannot predict Kaggle resolution.

## Harness and prompt repositories

| Source | Ready mechanism | Transfer/limit |
|---|---|---|
| [Official Kaggle competition](https://www.kaggle.com/competitions/gemma-4-developer-agent), local `data/sample_submission/` | Baseline YAML/prompts/tools | Only submission runtime; pin actual kit |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) | Thin shell/action loop, compact prompts | Port the policy to supported ADK |
| [SWE-agent](https://github.com/SWE-agent/SWE-agent), [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html) | ACI, edit/navigation/tool-error handling | Match our tool contracts/output caps |
| [Agentless](https://github.com/OpenAutoCoder/Agentless), [paper](https://arxiv.org/abs/2407.01489) | Localize → repair → validate | Fixed stages vs flexible thin loop, paired compare |
| [live-SWE-agent](https://github.com/OpenAutoCoder/live-swe-agent) | Runtime policy adaptation | Check which behaviors expressible via allowed skills |
| [OpenHands](https://github.com/All-Hands-AI/OpenHands), [paper](https://openreview.net/forum?id=OJd3ayDDoF) | CodeAct tools, sandbox, review/TTS, teacher factory | Rich runtime for offline teachers; no browser/tools assumption in submission |
| [Qwen Code](https://github.com/QwenLM/qwen-code) | CLI action policies and prompts | Teacher/policy source; all scored inference remains Gemma |
| [OpenCode](https://github.com/anomalyco/opencode) | Tool UX, context, prompts | Product repo, not directly comparable SWE benchmark runtime |
| [RepoGraph](https://github.com/ozyyshr/RepoGraph), [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html) | Structured repo relationships | Our graph lacks directed-call/async completeness |
| [Repoformer](https://arxiv.org/abs/2403.10059) | Selective retrieval decision | Completion benchmark result; symbol lookup in our kit differs |
| [GEPA](https://github.com/gepa-ai/gepa), [paper](https://arxiv.org/abs/2507.19457) | Trace reflection, Pareto prompt/policy evolution | Offline dev search, restricted selection access |
| [gskill](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/) | SWE-smith+GEPA learned coding skills | Development repo families only; unseen-repo generalization unproven locally |
| [CASD](https://arxiv.org/abs/2609.26261) | One-pass corpus-scale static-trace analysis→behavioral rules | Agentic non-SWE benchmarks; compare on our dev traces and execution |
| [DSPy MIPROv2](https://dspy.ai/api/optimizers/MIPROv2/) | Joint instruction/example optimization | Safe dev demonstrations; port resulting text to ADK |

Reproduce mechanisms under common tools/budgets, then improve and ablate.
Compare root/analyzer prompts, tool examples and recovery policies. The exact matrix
is in [optimization.md](optimization.md).

## Executable data and miners

| Source | Reusable component | Conditions |
|---|---|---|
| [SWE-bench](https://github.com/SWE-bench/SWE-bench) | PR/issue schema, verifier, benchmark | Verified 500; [Lite test 300/dev 23](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/collect/make_lite/README.md), not 534 |
| [SWE-Gym](https://github.com/SWE-Gym/SWE-Gym), [paper](https://arxiv.org/abs/2412.21139) | 2438 executable Python tasks + trajectory methodology | Environments/repo overlap audit, pin release |
| [R2E-Gym](https://github.com/R2E-Gym/R2E-Gym) | Procedural environments, verifiers, DeepSWE reproductions | Repo Apache-2.0; Full vs Subset/Lite counts differ, don't mix |
| [SWE-smith](https://github.com/SWE-bench/SWE-smith), [paper](https://arxiv.org/abs/2504.21798) | Task synthesis, environments, 52k tasks/26k trajectories | Toolkit MIT; 250+ envs, Linux Docker, upstream licenses still apply |
| [SWE-rebench-V2 builder](https://github.com/SWE-rebench/SWE-rebench-V2), [dataset](https://huggingface.co/datasets/nebius/SWE-rebench-V2), [paper](https://arxiv.org/abs/2602.23866) | 32.1k multilingual rows with install/verifier metadata | Dataset CC BY 4.0; Python subset and upstream licenses; not 32k Python |
| [Nebius OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | Ready trajectory schema/examples | Audit tools/context/provenance and eval overlap |
| [OpenSWE/daVinci-Env](https://github.com/GAIR-NLP/OpenSWE), [paper](https://arxiv.org/abs/2603.13023) | Docker/eval synthesis and quality filtering | AGPL-3.0 framework; provide PR input/cache, audit source licenses and test isolation |
| [SWE-Factory](https://github.com/DeepSoftwareAnalytics/swe-factory), [paper](https://arxiv.org/abs/2506.10954) | Released collection→SWE-Builder→Fail2Pass pipeline | FSE2026 work; reject error-to-pass and inspect solver/evaluator separation |
| [SWE-Next](https://github.com/TIGER-AI-Lab/SWE-Next), [paper](https://arxiv.org/abs/2603.20691) | Real merged-PR pipeline, reusable repo-quarter profiles | Source reports 2308 curated instances; per-base verifier and synthetic-text leak audit |
| [Scale-SWE](https://arxiv.org/abs/2602.09892) | Broad real-PR mining and executable task construction | Paper-scale resources are not a local throughput commitment |
| [SWE-Universe](https://arxiv.org/abs/2602.02361) | Scalable PR → executable environment construction | Paper-scale multilingual corpus not presumed available/compatible locally |
| [Self-Play SWE-RL](https://proceedings.mlr.press/v306/wei26x.html) | Generate test-defined bug then repair | Synthetic shift; balanced real issues and strict verifier |

Ready datasets accelerate engineering and provide controls; our competition-like
GitHub miner remains part of the plan. Build external repo-disjoint validation before
repositories enter teacher/train pools. The detailed [tool catalog](data-tools.md)
covers discovery, parsing, building, cleaning, deduplication and generation.

## Competition-specific community tools — additional candidates

| Source | Candidate component | Evidence boundary |
|---|---|---|
| [gemma4-swe-kit](https://github.com/damsolanke/gemma4-swe-kit) | Fake-model smoke, renderer/parser probes, replay, time estimation and trace conversion | Apache-2.0; local MLX/GGUF proxy differs from scored QAT kernels. Recalibrate on exact L4; conversions require causal re-execution |
| [TFD-Agent](https://github.com/rajrajak99/gemma4-tfd-agent) | Reproducer-first localization/edit/traceback loop and example trajectories | Community prototype, not an established SOTA result; audit raw task IDs, denominators/repeats, actual verifier and license before use |
| [Ghostwriter](https://github.com/jscott3201/ghostwriter-rs) | Resumable trace generation, provenance and grading/export orchestration | Early-development Rust toolkit; generic reasoning grades are not SWE execution labels or proven Gemma improvement |
| [Flat Score, Amplified Failures](https://arxiv.org/abs/2607.27275) | Error-channel and shrinking-budget diagnostics for quantized tool agents | Non-SWE study; motivates local recovery/parser probes, not a measured Gemma effect |

These tools were found in the complete forum archive and checked at their primary
repositories/paper. They supplement the main matrix; popularity or a forum benchmark
does not bypass reproduction, applicability, exact-runtime or data-isolation gates.

## Post-training papers and implementations

| Work / primary source | Mechanism | Realistic transfer |
|---|---|---|
| [Kimi-Dev](https://arxiv.org/abs/2509.23045), [code](https://github.com/MoonshotAI/Kimi-Dev) | Skill priors → agentic adaptation | Localization/edit/reflection, then full loop; not early SFT now |
| [SWE-Master](https://arxiv.org/abs/2602.03411), [code](https://github.com/RUCAIBox/SWE-Master) | Long SFT + exec RL + context/LSP + TTS | Paper Qwen2.5-Coder-32B 61.4 pass@1 / 70.8 TTS@8; Gemma port unverified, TTS cost gate |
| [DeepSWE / rllm](https://github.com/agentica-project/rllm) | Outcome RL agent loop | Rollout infrastructure candidate, exact Gemma/tool/LoRA support to test |
| [SWE-RL](https://arxiv.org/abs/2502.18449), [code](https://github.com/facebookresearch/swe-rl) | Evolution data + similarity reward | Execution primary; code CC BY-NC is not commercial-permissive default |
| [SWE-World](https://arxiv.org/abs/2602.03419), [code](https://github.com/RUCAIBox/SWE-World) | Learned environment surrogate | Filtering/research only; verifier remains real execution |
| [Qwen3-Coder report](https://qwenlm.github.io/blog/qwen3-coder/) | Large-scale code/agent training | Teacher/pipeline mechanisms, not copied expected scores |
| [Qwen3-Coder-Next report](https://arxiv.org/abs/2603.00729) | Multi-scaffold agent training | Tool diversity → one compatible student |
| [DPO](https://arxiv.org/abs/2305.18290) / [KTO](https://arxiv.org/abs/2402.01306) | Offline paired / binary preference | Comparable contexts, execution labels, careful noisy failures |
| [DeepSeekMath GRPO](https://arxiv.org/abs/2402.03300) | Group on-policy advantages | Execution-adapted rollout loop, not math result transfer |
| [RLOO](https://arxiv.org/abs/2402.14740) / [PPO](https://arxiv.org/abs/1707.06347) | Policy gradient alternatives | Baselines for cost/stability; PPO is on-policy |
| [DAPO](https://arxiv.org/abs/2503.14476) | Dynamic sampling, clipping, scalable RL | No demonstrated win on our SWE/Gemma; compatibility candidate |
| [GSPO](https://arxiv.org/abs/2507.18071) | Sequence-level importance and clipping | Particularly motivated by MoE; Gemma dense benefit needs eval |
| [Hindsight Hint Distillation](https://arxiv.org/abs/2605.11556) | Scaffold reasoning/repair from answers without CoT | Compare hinted recovery and unhinted policy; don't leak hidden hints |
| [Socratic-SWE](https://arxiv.org/abs/2606.07412) | Trace-derived skills and self-evolving curriculum | Verified targeted tasks, independent repo validation |
| [PivotOPD, Sep 30](https://arxiv.org/abs/2609.40285), [project](https://research.nvidia.com/labs/lpr/pivotopd/) | Pivotal error diagnosis + preventive reverse-KL / recovery forward-KL | Author reports Nemotron-3.5 SWE Verified +3.2%; not Gemma result, distributions needed for exact objective |
| [Privileged Self-Practice, Sep 24](https://arxiv.org/abs/2609.29051) | Privileged hints in sampler, unchanged GRPO | Contrasts harmful naive privileged imitation in author setups |
| [SWE-MILE, Sep 26](https://arxiv.org/abs/2609.32631) | Milestone potentials + isolated shadow verification | Training-only process credit; no hidden-test access at inference |
| [One-to-More / More-to-One, Sep 20](https://arxiv.org/abs/2609.23377) | Category experts, RRE, MOPD consolidation | Consolidate one deployable student; per-category regression control |

These September 2026 works are recent preprints, not settled universal recipes.
Default plan and data gates — [training.md](training.md). Start with reproducible
SFT/action baseline **after** A+B+C; compare branches rather than force every method
into one long chain. Recovery is central research priority, not a preclaimed gain.

## Frameworks / compatibility candidates

[TRL SFT/tool support](https://huggingface.co/docs/trl/en/sft_trainer),
[PEFT](https://github.com/huggingface/peft), [verl](https://github.com/volcengine/verl),
[SkyRL](https://github.com/NovaSky-AI/SkyRL), [rllm](https://github.com/agentica-project/rllm),
[SWE-Master](https://github.com/RUCAIBox/SWE-Master),
[Google Gemma model formats](https://ai.google.dev/gemma/docs/core).
Pin actual commits/packages, inspect templates and test export/serving parity;
general framework features ≠ ready compatibility with our QAT student/compiler.

## Teachers: verified availability vs candidates

| Teacher | Verified primary metadata | Selection policy |
|---|---|---|
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), [official repo](https://github.com/zai-org/GLM-5) | 744B-A40B FP8; **custom [GLM-5.3 license](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)**, not simply MIT | Hard-task candidate; measure 8×H200 TP/KV/time, API terms separately |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), [official repo](https://github.com/zai-org/GLM-5) | Official release lists 320B-A18B FP8 | Mid-tier bake-off candidate, inspect exact revision/license |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 27B language model, native VL, Apache-2.0, thinking controls | Strong cost baseline; no assumption that larger GLM always wins |
| [Qwen3-Coder](https://qwenlm.github.io/blog/qwen3-coder/) / [Next](https://arxiv.org/abs/2603.00729) | Public coding-agent family/report | Pin exact checkpoint/config/license; compare same tasks/tool budget |
| [MiniMax](https://huggingface.co/MiniMaxAI), [DeepSeek](https://huggingface.co/deepseek-ai), [Kimi](https://huggingface.co/moonshotai), Qwen API variants | Optional model-family candidates | Confirm exact current model ID, weights/API, ≤1T if local policy, licensing and budget before rollout |

No fixed 55/25/20 mix, no guessed 1T ceilings from model names, no unverifiable
cross-harness SWE score ranking. Evaluate pass@1, accepted trajectories/hour,
student-context feasibility and recovery coverage. Claude/GPT/Gemini can be considered
offline teachers only if actual provider terms and competition rules allow the use.
Competition [distillation answer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742807)
does not grant rights beyond external model licenses.

## Competition facts with dated evidence

Review date **2026-10-04**. Official pages are cached in
[competition intelligence](../../about_task/README.md); full topic/comment coverage
and hashes are in the [discussion manifest](../../about_task/discussions_snapshot/2026-10-04/manifest.json).

| Fact / issue | Primary source / status |
|---|---|
| Allowed base, packaging, 12h stage1 | [Rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules), [cached rules](../../about_task/rules.md); exact effective config needs runtime probe |
| ~120 total hidden split public/private | [Organizer response](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744258) |
| Sequential task evaluation | [Organizer response](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743063) |
| Global budget / parallel limitations | [Organizer response](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743964) |
| LoRA wipe | [Organizer response](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743508): fixed wheelhouse v23, still run sentinel exact pin |
| Local kit | [Discussion](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745143) + local HARNESS_README |
| Private repos not the four public ones | [Organizer response](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744951) |
| Graph/search gaps | [Community audit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745731) + [local observations](optimization.md#corrected-retrieval-contract); community retrieval percentages not reproduced |
| Thinking flag behavior | [Discussion](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745059); version-specific, verify locally |
| Loop reliability | [Participant report](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745774); not our baseline measurements |

## Ready collection, curation and generation tools

See [data-tools.md](data-tools.md) for GitHub REST/GHArchive, SWE-bench collectors,
SWE-rebench-V2, OpenSWE, SWE-Factory, SWE-Next, SWE-smith, R2E-Gym, DataTrove,
NeMo Curator/Data Designer, Data-Juicer, distilabel, Tree-sitter and unified-diff parsing. A paper, released dataset and
usable construction toolkit have different availability; record that distinction.

## Registry maintenance

Every reproduction run records source URL + commit/paper version + date; every
candidate ends with adopted/rejected/blocked/pending and evidence exp_id.
Refresh upstream changes before costly use; don't rewrite a pin mid paired run.
Current registry status: source review completed, **model experiments not run**.
Update the active registry and plan in place. Keep source pins and actual experimental
evidence, without superseded research copies or routine-maintenance run folders.

## Coverage and freshness

The registry covers directly transferable harness/prompt mechanisms, executable-data
builders, strong-teacher candidates and SFT/preference/on-policy/RL/recovery branches.
It is a dated review, not a claim that every 2026 publication was found or reproduced.
Primary sources and applicability are recorded in the tables above; priorities are in
the [active plan](../../about_task/gpt_research/deep-research-report.md).
Every implementation run pins its source commit and paper version. Refresh sources
before costly work; review new competition discussions before changing hard constraints.
