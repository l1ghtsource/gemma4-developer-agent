# Gemma 4 Developer Agent

Research and tooling for the Kaggle competition: select a coding-agent harness,
collect executable software-engineering tasks, generate verified trajectories,
and post-train `gemma-4-31b-it-qat-w4a16-ct` with LoRA.

The final training lineage is **base Gemma → Andrey's RFT `pi1` → online outcome
RL406 → final step104 adapter**. The repository also contains our task/trajectory
factory and an earlier rejected action-SFT branch.
The latest completed comparison uses five fresh repeats per model on TUNE159:
base **32.96%** mean pass@1, final RFT+RL **34.21%**. This development comparison
does not establish an advantage. See [experiment407](experiments/2026-11-04_407_base-final-five-repeats/experiment.md).

## 1. Harness selection

We started from Andrey's no-LoRA baseline and compared public agent systems under
declared common task and runtime budgets. Native upstream runs and ports to the
competition's ADK were recorded separately: a port changes the execution contract
and is not an exact reproduction of the original agent.

| Candidate | Mechanism explored |
|---|---|
| mini-SWE-agent | Thin action/observation loop and shell tools |
| live-SWE-agent | Shell loop with tool creation and reuse |
| SWE-agent | Repository navigation, structured editing and error handling |
| Agentless | Separate localization, repair, reproduction and patch selection |
| RepoGraph–Agentless | Graph-assisted localization and repair in native experiments |
| OpenHands | CodeAct, skills, context condensation and critic/retry behavior |
| Qwen Code | Headless CLI, built-in tools and context management |
| OpenCode | CLI agent, child agents and context compaction |
| Andrey baseline | Direct single-agent repair with the competition tools |

Follow-up experiments varied recovery, exact edits, bounded reads, import checks
versus tests, early submission, context management, generation budgets, temperature
and separate analysis/review stages. Small adaptive task cohorts informed debugging;
complete comparisons used the same external317 development tasks.

**The retained harness reference was the baseline.** In the later matched
six-minute full-system comparison, unchanged baseline331 solved **106/317 (33.44%)**;
none of its staged descendants improved that count. Several added stages exhausted
the budget before final repair. Complete runtime accounting and real L4 deployment
qualification remained open. The [systems review](experiments/2026-10-08_071_baseline-recovery-v1-kaggle-cv2/experiment.md#baseline-full-systems331338)
owns the comparison and its limitations; [harness documentation](src/gemma4_agent/harnesses/README.md)
describes the implementations.

**The final RFT→RL line used Andrey's accessible `nv-t07` actor.** Its policy is a
direct search/read → minimal source edit → one import/compile check → submit loop,
with no pytest/unittest during solving. Private evaluation still runs the reward
tests. This actor was used consistently for RL collection and validation because
the original `pi1` deployment prompt was unavailable to our account. It is not an
exact replay of that earlier deployment. The [frozen actor](experiments/2026-11-01_406_exact-online-rloo/config/actor-source/agent.yaml)
and [RL406 registration](experiments/2026-11-01_406_exact-online-rloo/run.json)
record the source and effective overrides.

## 2. Open datasets and data collection

The merged task corpus combined public SWE sources, teammate-provided permitted
tasks and our own historical GitHub mining. We retained each source's original IDs,
base commits, issues, production/test patches, snapshots and provenance.

| Source | Role | Frozen rows before filtering |
|---|---|---:|
| Our GitHub issue/PR collection | Real historical Python repository tasks | 2,853 |
| Permitted Andrey ND2 pool | Additional teammate-provided task pool | 1,042 |
| External task pool | Additional permitted executable tasks | 62 |
| SWE-rebench | Public real-PR task source | 1,293 |
| SWE-smith | Public synthetic task source | 1,725 |
| **Total** | | **6,975** |

Public and teammate pools were ingested as task records with `instance_id`, `repo`,
`base_commit`, `problem_statement`, production `patch` and withheld `test_patch`.
Records were bound to retained base snapshots before review. Source records and
hashes remained distinct from derived repairs, duplicate aliases and model judgments.

Before model calls, we excluded protected owners/repositories and reserved holdouts,
then deduplicated connected task components. Checks cover original PR identity,
exact task/patch hashes and near-duplicate issue plus changed-code content. A
protected member excludes the whole duplicate component; aliases remain recorded.
The frozen candidate pool contained **4,812 tasks**: **1,740 own, 61 external,
1,288 rebench and 1,723 smith**. These are candidates, not 4,812 verified training
examples. Exact source counts and filtering provenance are in
[experiment390](experiments/2026-10-26_390_deepseek-issue-test-curation/experiment.md).

The original-only DeepSeek selection in
[experiment404](experiments/2026-10-31_404_deepseek-original-selection4812/experiment.md)
checked solution disclosure and issue/test alignment without repairs or a separate
reference review. It stopped after 74 outcomes: 43 accepted originals, 30 semantic
refusals and one context hold. Accepted rows still needed native reward validation.
The final RL run instead retained Andrey's existing **1,752-task training manifest**,
its **113 RFT validation exclusions** and unchanged **TUNE159** execution validation.
It did not train on the entire 4,812-task candidate corpus.

SWE-Gym, R2E-Gym and additional builders were also reviewed as possible tools or
control sources. Source review alone does not mean they were collected into this
corpus. The [source/tool catalog](skills/gemma4-developer-agent/data-tools.md)
records adoption boundaries and pinned source references.

## 3. Our data generator

The factory has two outputs: executable task environments and verified agent
trajectories. It constructs tasks from historical changes and preserves their
original behavioral requirements.

### Executable GitHub tasks

1. **Discover and collect.** Find Python repositories and merged PRs through GitHub,
   retain issue/PR links and historical text provenance, and resolve exact base/fix
   commits. The collector reuses Repo2RLEnv 0.9.3 components.
2. **Normalize and isolate.** Separate production changes from withheld tests,
   deduplicate tasks, exclude protected families and freeze base-only snapshots.
   Missing provenance or solution-bearing issue text blocks training eligibility.
3. **Build the environment.** Create pinned Linux amd64 Python 3.12 Docker
   environments with frozen dependencies and offline package assets. Test execution
   runs without network access.
4. **Verify the task.** Execute clean base, base plus withheld tests, and fixed code
   plus those tests in fresh environments. Require a meaningful nonempty
   FAIL_TO_PASS set, stable PASS_TO_PASS checks, clean reference results and repeated
   verification. Missing dependencies, collection errors and empty test runs do not
   count as bug signal.
5. **Export separate views.** Give the solver the original issue, clean base and
   base-derived retrieval assets. Keep gold patches, withheld tests and expected
   labels in evaluator-only storage. Native-valid tasks and competition-compatible
   tasks retain separate status.

The [data pipeline guide](src/gemma4_agent/data_pipeline/README.md) owns commands,
environment construction and export formats. As a bounded construction proof, the
initial pilot listed 120 PRs, normalized 16 candidates and exported three reviewed
tasks after execution and leakage checks; this was not a corpus-scale yield result.

### Verified trajectories

The earlier GLM factory used alignment review → reference-guided solving with real
tools → evidence-preserving action selection → fresh replay. Production references
were declared private teacher guidance; withheld tests stayed private to evaluation.
Selected actions kept their actual arguments and were re-executed from clean base
to obtain new observations. Reference-guided trajectories were not blind solves.

Later DeepSeek research moved toward blind online solving from the public issue
and base repository, preserving original native reasoning, tool calls, observations
and the final answer. Admission checks cover source provenance, fresh action replay,
repeated patch verification, factual/public-context review and complete student
token/time budgets. SFT exports supervise selected assistant targets and mask tool
observations; oversized records are refused rather than truncated.

Semantic task review, successful native execution and training-qualified trajectories
are separate outcomes. The DeepSeek pilots did not establish a qualified full
collection. The [trajectory guide](src/gemma4_agent/trajectories/README.md) and
[task-curation guide](src/gemma4_agent/task_curation/README.md) retain the exact
profiles, historical results and admission rules.

## 4. RFT

Rejection fine-tuning selects execution-verified successful rollouts and uses them
as supervised targets. Failed attempts remain in the collection record, while
environment observations serve as context rather than prediction targets.

**For the final lineage we reused Andrey's existing L9 `pi1` RFT checkpoint**, a
rank16 LoRA on the scored QAT Gemma base. It is a fixed development-selected
initialization, identified by SHA256
`b19967088253536a4941b068ae9d5eeec02c9833c0735fa3aced17569e5103fb`.
The registration preserves its data exclusions and exact checkpoint identity;
this repository does not contain a complete reproduction of the original `pi1`
RFT collection and training recipe. See the [training workflow](skills/gemma4-developer-agent/training.md#rft-initialized-rl--human-instruction2026-10-31).

Our own earlier supervised branch trained one epoch on **643 audited compressed
action-only trajectories**, with rank16 LoRA and masked observations. It was
ordinary trajectory SFT, separate from the inherited `pi1` RFT line. It solved
**12/60** matched development tasks versus **22/60** for the contemporaneous base
and was rejected. The records lacked a supervised assistant final answer, and
evaluation showed missing reasoning and repeated submissions. The data and adapter
remain preserved as a failed experiment, not final-model initialization.
[Experiment360](experiments/2026-10-14_360_gemma-action-sft643/experiment.md)
records the training, export and behavioral audit.

## 5. RL

The completed final run is
[RL406: exact-token online RLOO](experiments/2026-11-01_406_exact-online-rloo/experiment.md),
initialized afresh from original `pi1`. It replaces the earlier approximate RL405
recipe with fresh small-batch collection and explicit rollout/training correction.

1. **Sample from the current policy.** Take four fresh attempts per training task
   through the existing NativeSandbox. Capture actual prompt/output token IDs and
   vLLM processed behavior log probabilities, including sampling transformations.
2. **Compute execution rewards.** Use binary native success and leave-one-out
   advantages within each four-attempt task group. Infrastructure-affected groups
   are censored; valid equal-reward groups contribute zero policy gradient and
   remain in the denominator.
3. **Update the existing LoRA.** After at most 16 task groups, take one globally
   normalized optimizer step on sampled actor reasoning/actions. Observations and
   auxiliary summaries remain masked. The objective uses raw RLOO advantages,
   fixed 32,768-token normalization and detached token importance correction capped
   at 2. There is no CE anchor, reward-standard-deviation normalization or KL penalty.
4. **Export, reload and repeat.** Preserve Adam state, export one adapter, verify its
   serving reload and collect the next batch from the updated policy. Old-policy
   trajectories and evaluator gold are not actor inputs. The PPO-style ratio starts
   at 1 for the single update, so clipping is inactive in that step; capped token
   correction remains an approximation.

The registered run used four H200 GPUs, 24 native workers, one epoch over 1,752
tasks and 7,008 planned fresh attempts. Effective actor settings were T0.7,
top_p1.0, top_k=-1, 32K context, 8,192 output tokens, requested 4,096 thinking budget,
28 tool calls, 80 turns and eight minutes per task. The registered runtime overrides
the frozen source actor's top_p0.95 and uses neutral vLLM generation defaults.
These are research settings, not measured L4 certification.

Training closed after **110 task batches and 104 optimizer updates**. TUNE159 was
evaluated before training, every 32 actual updates and at the final checkpoint:
the contemporaneous RFT baseline solved **51/159**, and the final step104 solved
**56/159**. Full scientific cost/mask/export closure auditing remains pending.

The subsequent [five-repeat comparison407](experiments/2026-11-04_407_base-final-five-repeats/experiment.md)
compared the final adapter with original no-adapter Gemma under the same native
protocol. Base counts were **54, 50, 53, 50, 55 / 159**; final RFT+RL counts were
**52, 56, 55, 53, 56 / 159**. Mean pass@1 was **32.96% → 34.21%**. This repeatedly
used development set does not establish a quality advantage or blind transfer.
The final step104 package was prepared for manual Kaggle submission; the outcome
audit is complete, while scientific cost auditing remains pending.

## Start here

| Need | Document |
|---|---|
| Research priorities and next comparisons | [Research plan](about_task/gpt_research/deep-research-report.md) |
| Agent workflow and phase-specific instructions | [Project skill](skills/gemma4-developer-agent/SKILL.md) |
| Setup and local evaluation | [Runtime guide](runtime/README.md) |
| Experiment results | [Run index](experiments/README.md) |
| GitHub data collection | [Data pipeline](src/gemma4_agent/data_pipeline/README.md) |
| Issue/test review and original-only selection | [Task curation](src/gemma4_agent/task_curation/README.md) |
| Teacher generation, replay and export | [Trajectory factory](src/gemma4_agent/trajectories/README.md) |
| SFT and exact-token online RL | [Training implementation](src/gemma4_agent/training/README.md) |
| Official sources and discussions | [Source index](about_task/README.md) |

## Development

Use Python 3.13 and the locked uv environment:

```bash
make setup
make check
make split-check  # Requires the downloaded local task data.
```

`make help` lists project commands. Serving and evaluation use a separate Linux
Python 3.12 environment; see the runtime guide before starting GPU work.

Reusable logic lives in `src/gemma4_agent/<topic>/`, CLI entry points and small
operational helpers in `scripts/<topic>/`, and tests in `tests/<topic>/`.
Development conventions are maintained in [AGENTS.md](AGENTS.md).
Large models, datasets, runtime logs and credentials are excluded from Git.
