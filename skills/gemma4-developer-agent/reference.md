# Research registry — sources and applicability, 2026-10-10

Primary sources define a research queue, not a cross-benchmark ranking. Phase order:
[SKILL.md](SKILL.md); validation: [cv_v2](validation.md). Listed methods are candidates,
not locally reproduced wins. Paper pass@k/TTS scores cannot predict Kaggle resolution.

## Harness and prompt repositories

| Source | Ready mechanism | Transfer/limit |
|---|---|---|
| [Official Kaggle competition](https://www.kaggle.com/competitions/gemma-4-developer-agent), local `data/sample_submission/` | Baseline YAML/prompts/tools | Only submission runtime; pin actual kit |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) | Thin shell/action loop, compact prompts | Port the policy to supported ADK |
| [SWE-agent](https://github.com/SWE-agent/SWE-agent), [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html) | ACI, edit/navigation/tool-error handling | Match our tool contracts/output caps |
| [SWE-Edit](https://github.com/microsoft/SWE-Edit), [paper](https://arxiv.org/abs/2604.26102) | Separate viewer/editor context and format-sensitive editing | Same-Gemma roles must share the task clock; trained adaptive editor gains do not transfer automatically. Local deterministic contract tools are inspired variants, not a reproduction |
| [Agentless](https://github.com/OpenAutoCoder/Agentless), [paper](https://arxiv.org/abs/2407.01489) | Localize → repair → validate | Fixed stages vs flexible thin loop, paired compare |
| [live-SWE-agent](https://github.com/OpenAutoCoder/live-swe-agent) | Runtime policy adaptation | Check which behaviors expressible via allowed skills |
| [OpenHands](https://github.com/All-Hands-AI/OpenHands), [paper](https://openreview.net/forum?id=OJd3ayDDoF) | CodeAct tools, sandbox, review/TTS, teacher factory | Rich runtime for offline teachers; no browser/tools assumption in submission |
| [Qwen Code](https://github.com/QwenLM/qwen-code) | CLI action policies and prompts | Teacher/policy source; all scored inference remains Gemma |
| [OpenCode](https://github.com/anomalyco/opencode) | Tool UX, context, prompts | Product repo, not directly comparable SWE benchmark runtime |
| [RepoGraph](https://github.com/ozyyshr/RepoGraph), [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html) | Structured repo relationships | Our graph lacks directed-call/async completeness |
| [LocAgent](https://github.com/gersteinlab/LocAgent), [paper v1](https://arxiv.org/html/2503.09089v1) | Entity search, directed dependency navigation and folded/preview/full source observations | Localization framework; its model training and repair pass@10 are separate mechanisms. A deterministic bounded source-navigation skill is an inspired component, not the complete agent. Pin source and measure indexing plus model cost before reproduction |
| [Repoformer paper](https://arxiv.org/abs/2403.10059v2), [authors' code](https://github.com/amazon-science/Repoformer) | Trained StarCoderBase retrieval selector and completion model with two added tokens | Completion framework, without a SWE issue-to-patch agent. A Gemma-only reproduction needs separate selector training, compatible tokenization and an agent integration; a retrieval prompt is not the original learned policy |
| [SWE-Pruner](https://github.com/Ayanami1314/swe-pruner), [paper v1](https://arxiv.org/html/2601.16746v1) | Goal-conditioned line selection using a trained auxiliary neural skimmer | Requires separate model assets and retrieval middleware. A bounded AST source view does not reproduce neural pruning; additional-model and exact deployment compatibility remain unverified |
| [SWE-Pruner Pro](https://github.com/Ayanami1314/swe-pruner-pro), [paper](https://arxiv.org/abs/2607.18213) | Line masks from backbone hidden states through a trained pruning head | Released implementation requires hidden-state access and patched SGLang. Those serving mechanisms are absent from the current declared Kaggle YAML/skill package; no local reproduction or quality claim |
| [GEPA](https://github.com/gepa-ai/gepa), [paper](https://arxiv.org/abs/2507.19457) | Trace reflection, Pareto prompt/policy evolution | Offline dev search, restricted selection access |
| [gskill](https://gepa-ai.github.io/gepa/blog/2026/02/18/automatically-learning-skills-for-coding-agents/) | SWE-smith+GEPA learned coding skills | Development repo families only; unseen-repo generalization unproven locally |
| [CASD](https://arxiv.org/abs/2609.26261) | One-pass corpus-scale static-trace analysis→behavioral rules | Agentic non-SWE benchmarks; compare on our dev traces and execution |
| [DSPy MIPROv2](https://dspy.ai/api/optimizers/MIPROv2/) | Joint instruction/example optimization | Safe dev demonstrations; port resulting text to ADK |

Reproduce mechanisms under common tools/budgets, then improve and ablate.
Compare root/analyzer prompts, tool examples and recovery policies. The exact matrix
is in [optimization.md](optimization.md).

## Executable datasets and trajectory controls

| Source | Reusable component | Conditions |
|---|---|---|
| [SWE-bench](https://github.com/SWE-bench/SWE-bench) | PR/issue schema, verifier, benchmark | Verified 500; [Lite test 300/dev 23](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/collect/make_lite/README.md), not 534 |
| [SWE-Gym](https://github.com/SWE-Gym/SWE-Gym), [paper](https://arxiv.org/abs/2412.21139) | 2438 executable Python tasks + trajectory methodology | Environments/repo overlap audit, pin release |
| [R2E-Gym](https://github.com/R2E-Gym/R2E-Gym) | Procedural environments, verifiers, DeepSWE reproductions | Repo Apache-2.0; Full vs Subset/Lite counts differ, don't mix |
| [SWE-smith](https://github.com/SWE-bench/SWE-smith), [paper](https://arxiv.org/abs/2504.21798) | Task synthesis, environments, 52k tasks/26k trajectories | Toolkit MIT; 250+ envs, Linux Docker, upstream licenses still apply |
| [SWE-rebench-V2 dataset](https://huggingface.co/datasets/nebius/SWE-rebench-V2), [paper](https://arxiv.org/abs/2602.23866) | 32.1k multilingual rows with install/verifier metadata | Dataset CC BY 4.0; Python subset and upstream licenses; not 32k Python |
| [Nebius OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | Ready trajectory schema/examples | Audit tools/context/provenance and eval overlap |
| [SWE-Next](https://github.com/TIGER-AI-Lab/SWE-Next), [paper](https://arxiv.org/abs/2603.20691) | Real merged-PR pipeline, reusable repo-quarter profiles | Source reports 2308 curated instances; per-base verifier and synthetic-text leak audit |
| [Self-Play SWE-RL](https://proceedings.mlr.press/v306/wei26x.html) | Generate test-defined bug then repair | Synthetic shift; balanced real issues and strict verifier |

These are dataset/control sources. Construction toolkit availability, source audits
and adoption choices are maintained in [data-tools.md](data-tools.md).

### Executable SWE training review — 2026-10-31

Targeted primary-source review for original-only selection404 and a hypothetical
200-task training pool. This is not an exhaustive2026 leaderboard or a measured
Gemma gain. Cross-paper scores use different harnesses, budgets and evaluation sets.

| Primary source read | Evidence relevant to our decision | Boundary |
|---|---|---|
| [Arctic-SWE, Oct17](https://arxiv.org/html/2610.24914v1), sections3–5 and appendixE | Raw3606-task R2E-Gym RL already improves its4B; execution-grounded curation further helps. Its160-task overfit diagnostic tests training integrity. Counterfactual wrong and correct-alternative patches test reward weaknesses in both directions. | Qwen results, not Gemma. Judge probe records are not independently replayed; passing finite probes is not a correctness proof. |
| [FrogNano, Sep7/v5Oct5](https://arxiv.org/html/2609.07925v5), sections3–5 | Policy-relative learnability, groups of8, binary execution reward, assistant-token loss and refreshed synthetic curricula. A roughly300-task real-data baseline also improves. | Around1500 environments over five curricula, not200 fixed tasks. Verified guides validation; other benchmarks supply transfer evidence. |
| [SWE-Master, Feb3](https://arxiv.org/html/2602.03411v1), sections3.2–3.4 | Verified trajectory SFT then execution RL; filter malformed/overlong traces and estimate difficulty from repeated rollouts. Mask environment observations. Binary F2P/P2P reward and group-relative optimization. | Its60K SFT instances and long context do not prescribe our training sequence or memory fit. |
| [SWE-rebench V2, Feb27](https://arxiv.org/html/2602.23866v1), sections3.3–4.3 | Run pre/post-fix full suites, retain an F2P signal, judge issue clarity and tag test coupling/naming/dependency concerns. | Execution and clarity filtering do not certify every assertion or reward. |
| [SWE-Universe, Feb2](https://arxiv.org/html/2602.02361v1), sections2.1–2.2/5.2 | Validate verifier behavior on buggy/fixed states, detect source-pattern shortcuts, use policy rollouts for difficulty selection. Authors explicitly retain quality limitations. | Agent-built verification and judge accuracy do not establish ideal labels; massive scale differs from ours. |
| [Agent Lightning1.0, Oct7](https://www.microsoft.com/en-us/research/blog/agent-lightning-v1-0-a-3500-line-lightweight-agentic-rl-framework-for-training-agents-with-real-harnesses/) | Train through the deployed harness; preserve sampled tokens/logprobs and compute advantages/normalization at rollout level. About6000samples in the reported coding example. | General harness support is not verified support for our Gemma/QAT/LoRA path. |
| [SWE-Lego, Jan4](https://arxiv.org/html/2601.01426v1), sections2.3–3 | SFT-only control: validated trajectories, anti-cheating filters, selective error masking and curriculum. | SFT can be competitive; its masking rule is a candidate, not automatic justification to erase recovery actions. |
| [DeepSWE,2025 predecessor](https://huggingface.co/agentica-org/DeepSWE-Preview/blob/main/README.md), training recipe | RL without task-specific SFT,4500R2E-Gym problems, binary execution reward and modified group-relative loss. | Historical recipe, not2026 frontier ranking. Its best-of16 and pass@1 differ. |

Proposed next experiment and reward semantics belong in
[training.md](training.md#original-only-small-pool-proposal).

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
| [Patches-to-Trajectories](https://arxiv.org/abs/2605.21996) | Private reference-derived process graph and executed prefix-grounded segment curation | Candidate mechanism; no Gemma/student-budget transfer established; never reconstruct observations or rewrite completed traces |
| [SWE-Prime](https://arxiv.org/abs/2608.27449) | Trajectory and segment selection for SFT | New prefix/provenance contract and measured downstream transfer required; no old quarantined record promotion |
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

### SWE trajectory construction review — 2026-10-18

The primary-source review compared collection mechanisms, not leaderboard scores.
It read the method/collection sections of twelve papers and inspected pinned
SWE-Gym, SWE-smith, R2E-Gym and SWE-Master code or collection instructions. Download
hashes and inspected revisions are in ignored
`.runtime/diagnostics/trajectory-literature/20261018/`. This is a targeted review,
not a claim to have exhaustively evaluated every published method.

| Recipe | What actually becomes supervision | Adoption boundary |
|---|---|---|
| [SWE-Gym](https://arxiv.org/html/2412.21139v1), [R2E-Gym](https://arxiv.org/html/2504.07164v1), [SWE-smith](https://arxiv.org/html/2504.21798v1) | Real teacher interactions, terminal execution filtering, bounded resampling | Necessary executable baseline; passing patches alone do not certify reasoning. R2E-Gym used a32K trajectory bound, but different tools and action/time caps |
| [SWE-Master](https://arxiv.org/html/2602.03411v1) | Teacher native reasoning and calls, success/format/length/difficulty filters, observation loss masking | Its80K context extension and LSP scaffold do not transfer automatically to our32K/8K contract; do not copy its format-repair turns |
| [HHD](https://arxiv.org/html/2605.11556v1), [SWE-Bench++](https://arxiv.org/html/2512.17419v1) | Fresh actual rollouts under private strategic/localization guidance | Guidance can rescue discovery. Removing the guidance from training input does not itself establish causal grounding of the retained reasoning |
| [FailForge](https://arxiv.org/html/2608.08570v1) | New skill-guided teacher rollouts; the injected skill is removed while original actions/reasoning remain | Adds procedural recovery and leakage filtering. Its diagnostic use of hidden test outputs is outside our solving-feedback contract; do not reproduce that channel |
| [P2T](https://arxiv.org/html/2605.21996v1) | Private prerequisite DAG, real continuation windows, targeted alternatives, progress/length selection | The closest collection mechanism. Its reported method permits localized mutation and treats blind seed grounding as automatically satisfied; our adaptation generates new native alternatives and assesses every branch |
| [SWE-Prime](https://arxiv.org/html/2608.27449v1) | Full successful context retained, only selected semantic segments contribute loss | A new masking objective would need a separately registered training contract. It cannot manufacture missing successful paths or promote quarantined records |
| [Kimi-Dev](https://arxiv.org/html/2509.23045v1) | Localization/repair/check skill priors, then agent adaptation | Supports staged acquisition rather than relying on long wandering episodes; not a task-plus-patch trace converter |
| [Privileged Self-Practice](https://arxiv.org/html/2609.29051v1), [SWE-MILE](https://arxiv.org/html/2609.32631v1) | Privileged sampling or isolated milestone credit for execution-based RL | Relevant warnings/process signals; neither is permission to start RL/SFT or feed private evaluation back into our actor |

Additional primary method sections were read after381 registration; they do not
change that active comparison. Their raw inputs are in the same cache under
`additional-primary-reads-v1.json`. SWE-RL v2 HTML is incomplete after its reward
section, so this review does not claim to have read its missing experimental details.

| Additional recipe | Supervision or objective | Boundary for this collector |
|---|---|---|
| [SWE-Fixer](https://arxiv.org/html/2501.05040v3) | Separate retrieval/editing SFT; gold patch conditions retrospective rationale generation | A useful editing baseline, not an actual online SDK trajectory. Its retrospective explanation cannot substitute for our original native reasoning; its64K context and oracle-file training differ from our agent inputs |
| [SWE-RL](https://arxiv.org/html/2502.18449v2) | Policy sees issue/code; oracle patch supplies format/patch-similarity reward | This is GRPO on code edits rather than an SFT rollout collector. Patch similarity is not execution correctness; no RL/training authority follows |
| [SWE-Playground](https://arxiv.org/html/2512.12216v2) | Generated projects/tasks/checklists, actual test-writing and implementation interactions | Supports skill diversity and execution-rich data; it does not convert our fixed task-plus-patch set automatically. Its reported704 trajectories and longer interaction density are not a local yield or fit guarantee |

These mechanisms solve different training problems. Outcome-filtered interaction,
privileged continuation and retrospective code-edit rationalization are distinct
supervision distributions. No source guarantees that every fixed task yields a
useful online trace within this harness, or that a given SFT corpus improves Gemma.
The current graph component must establish that locally before any scale decision.

### Further SFT recipes and their actual acceptance targets

Read the primary method sections below after382 registration; they did not change
its frozen inputs. Text/hash receipts are in
`.runtime/diagnostics/trajectory-literature/20261018/sft-generation-primary-reads-v2.json`.
This extends the review, without claiming exhaustive coverage or local reproduction.

- [SWE-Lego](https://arxiv.org/html/2601.01426v1), sections2.3/3.1/3.3: Qwen3-Coder-480B
  runs in OpenHands0.53 for up to100turns, followed by execution/behavior filtering.
  Its18.1k mixture includes14.1k resolved and4k localization-only semi-resolved traces.
  Error masking keeps the whole history but removes loss on malformed/error actions;
  reproduction and test failures are explicitly exempt. Training uses128K context.
  Its tool-argument repairs and partial targets differ from our immutable-action,
  full-path32K/8K contract; neither silently transfers to old records.
- [Open-SWE-Traces](https://arxiv.org/html/2606.16038v1), sections2/4.3/AppendixA:
  real OpenHands/SWE-agent rollouts use MiniMax-M2.5 native thinking and Qwen3.5-122B
  non-thinking. Filtering rejects runtime-incomplete, empty/test-editing and malformed
  interactions, then normalizes roles/actions while retaining native reasoning.
  The training mixture includes unresolved cases, not only successful solutions;
  SFT context131072 and inference256K/250turns differ substantially from our limits.
  The [pinned dataset card](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/ad4805a5aa7de70d99cab0bb8f99b15304c76de0/README.md)
  separately records resolved, unresolved and unknown status. Dataset size is not
  qualified solve yield; its narrative40.6% does not equal65244/207489, so do not
  transfer that percentage or silently choose a denominator. No rows were downloaded.
- [SERA](https://arxiv.org/html/2601.20789v1), sections3/5.1/5.2/5.4: GLM teachers
  perform a change rollout, convert it to a synthetic PR, then independently replay
  the requested change. Selection uses line-level patch recall rather than functional
  tests; even its term hard-verified means recall1, not passing behavior. Native
  reasoning is retained. Its32K training ablations favor complete/minimally truncated
  data and do not establish a benefit from stricter recall thresholds. This supports
  a distinct skill-imitation research target, not automatic qualification of our
  fixed issues or permission to truncate/promote failed historical traces. Static
  [source review](https://github.com/allenai/SERA/tree/1ca8673bd527b164dc9eb89841c96416ec8ce1a7)
  pins README, config, distillation and postprocessing files. Its formatting code
  can keep only think-tag text and wrap commentary in think tags when missing;
  that projection cannot substitute for our original native-reasoning quota.
  Downloaded code was not executed and no dataset/evaluation rows were read.
- [DeepSWE's official recipe](https://huggingface.co/agentica-org/DeepSWE-Preview)
  uses outcome RL without SFT,64K evaluation and100environment steps. It is not an
  SFT collector reproduction or evidence of fit within this student's constraints.

These sources distinguish task-solution supervision from broader skill imitation.
Any different partial-target/loss policy needs its own fresh data contract and
measured downstream experiment. The current complete-path gates and raw-record
quarantine stay unchanged; no training, scale choice or new method follows from
reading a paper while382 runs.

Engineering choice: a declared P2T/HHD adaptation with a private graph and fresh
native four-action windows. Keep a live goal-conditioned path, compare a blind
branch only after real prefix replay matches every original observation, and choose
the shortest grounded window that establishes a new prerequisite. One exploration
window without progress is allowed; repeated stalls terminate the attempt. Replay
divergence rejects that comparison branch and retains its actual outputs and cost.
Commit the whole actual chosen window; do not edit thoughts, splice observations,
invent rollback state or claim stock P2T reproduction. Terminal success, useful
reasoning and student transfer remain separately measured requirements. Component
usage and exact limits belong to the trajectory README.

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

## Coverage and freshness

The registry covers harness/prompt methods, dataset controls, teacher candidates
and post-training research. Data-tool adoption has its own catalog.
It is a dated review, not a claim that every 2026 publication was found or reproduced.
Primary sources and applicability are recorded in the tables above; priorities are in
the [active plan](../../about_task/gpt_research/deep-research-report.md).
Every implementation run pins its source commit and paper version. Refresh sources
before costly work; review new competition discussions before changing hard constraints.
