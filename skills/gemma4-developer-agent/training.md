# Gemma post-training — after A+B and teacher factory C

This is the stage D research queue. The active plan and direct user authorization
determine when training starts. Data contract: [mining.md](mining.md).
Current comparisons use the active [cv_v2](validation.md) external_dev protocol;
protected historical cv_v1 feedback stays closed. Primary sources:
[reference.md](reference.md). Published scores are not our results.

## RFT-initialized RL — human instruction2026-10-31

On2026-11-01 the human requested correction of405's rollout/training consistency,
SFT encoding, objective and update cadence. The maintained implementation and usage
are in the [training README](../../src/gemma4_agent/training/README.md#exact-token-online-rl).
Its declared method uses exact sampled token IDs and processed behavior logprobs,
decoupled capped token importance correction, fixed-length-normalized RLOO/PPO and
fresh small batches after every update. It removes the old negative-mass balancing
and CE anchor. It follows the objective structure in
[SWE-Master section3.4](https://arxiv.org/html/2602.03411v1#S3.SS4) and explicitly
declares the additional rollout correction described in
[verl](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html).
This is a new protocol, not an established Gemma gain or exact reproduction of every
SWE paper. Require actual capture/scoring/update/reload proofs and a newly registered
bounded run before expansion. Preserve the old405 scientific inputs below.

The human stopped selection404 and explicitly authorized new RL from Andrey's best
RFT line on his training tasks, retaining his validation; expansion to all available
permitted training tasks follows. This supersedes the earlier research-only/no-launch
instruction below. Do not resume stopped collection or old RL chains.

Use the original L9 pi1 checkpoint (b1996708...) as a fixed, reproducible RFT starting
point; pi1 is a development-selected line, not a universally established best model.
Its frozen manifest has1752 training tasks and113 RFT validation tasks. Retain
Andrey's TUNE159 without hints as execution development validation. His source
manifest also excludes protected owners, H_off and other reserved sets. Keep these
boundaries when expanding; do not redefine validation from our selected originals.

New experiment405 first collects four fresh T0.7 attempts per deterministic32-task
training screen, then binary-outcome RLOO/PPO initialized and referenced to pi1. A
new policy collects fresh groups for the full1752-task round. Native infrastructure
failures are censored; zero reward variance is not evidence of invalid tasks. Keep
assistant reasoning/actions and exact journal/encoder lineage; no old policy rollouts,
gold patches or evaluator labels enter the actor. Keep original issues/tests.

The accessible Andrey nv-t07 actor is used for both collection and unchanged paired
validation because the original pi1 deployment system prompt is unreadable to this
account. This harness choice is declared, not an exact replay of his earlier pi1
validation. Preserve T0.7/top_p0.95,8192 completion,4096 thinking,28tools/80turns/8minutes,
240second command timeout and native virtual-L4 pace1.0 for the new comparison.

Reuse his frozen encoder/PPO implementation, not hardcoded old shell chains. The
trainer uses BF16-dequantized QAT/reference probabilities, T-corrected softmax without
nucleus truncation, clipped signed advantages, negative token-mass balancing and a
success CE anchor. This is approximate PPO with declared biases, not exact sampled
vLLM importance ratios or a claim that the unsuccessful historical recipe now gains.
Require init/reference parity before updates, finite gradients and adapter reload;
compare the untouched RFT baseline and both new checkpoints on the same TUNE159.
Training loss/reward cannot establish transfer. GPU allocation is our4–7 only; never
stop foreign0–3. Operational failures retain evidence and stop without hidden retries. The human
explicitly authorized the2026-10-31 storage correction and new continuation. All
working files, caches, native sandboxes and IPC directories resolve under
/data/projects/ryzhichkin. Check real temporary paths, writable targets, capacity
and socket lengths before entry; retain at least40GiB during execution. Continuation
v4 retains17 previous observations (1pass/3fail/13infra), censors3 missing attempts
and skips that entered group instead of replaying it. The remaining27 pilot tasks
then run as registered; partial cost/coverage stays explicit.

## Original-only small-pool proposal

Human instruction2026-10-31: research execution RL/RFT after unchanged task selection;
no repair and no new training launch in this research turn. The primary-source
review is in [reference.md](reference.md#executable-swe-training-review--2026-10-31).
A hypothetical200 accepted originals are a pilot resource, not a promised top score.
They are environments; repeated student attempts produce the trajectories.

1. Retain selection404 outcomes. On accepted originals, use existing NativeSandbox
   and the actual reward runner to confirm meaningful base failures, reference passes,
   parsed required tests and stable execution. No issue/test edits. Hold concrete
   unsupported-counter or shortcut cases; inspect a random sample rather than demand
   universal proof of correctness. Preserve environment failures as censored outcomes.
2. Keep active external317 development evaluation separate. Freeze a small disjoint
   development screen before training and use the full active protocol for promotion;
   it remains adaptively used external_dev, not a newly blind holdout. Dedup training
   families against protected data. Report repository diversity, not only task count.
3. Measure the actual Gemma baseline with4–8 independent attempts per task, all using
   its deployment harness and permitted context/time budget. At200tasks this is800–1600
   rollouts. Zero successes do not establish a bad task. Mixed outcomes indicate useful
   group-relative signal; saturated tasks still provide replay/regression checks.
4. First verify the tokenizer, sampled-token/logprob lineage, assistant/tool loss masks,
   clean termination, reward and adapter step/reload on a tiny technical test. Then use
   a16–32-task learnable diagnostic to establish actual training gain. Training-set
   memorization only diagnoses the learning loop; it is not downstream transfer.
5. Compare unchanged baseline, verified-success RFT and a small on-policy group-relative
   RL arm under measured compute. Start with4–8 attempts/group. Direct RL is the leading
   option if baseline successes are available; limited verified RFT is conditional on
   weak exploration/tool use, not a mandatory stage. Do not reuse rejected360 data.
6. Use reward1 for clean submission passing required F2P/P2P in a fresh verifier,0 for
   validly evaluated incorrect patches. Infrastructure failure has no correctness label
   and is masked from the update; retain its cost/rate. Keep evaluator tests/labels and
   reference patches outside actor context; discard actor test/config edits before
   grading. Train assistant reasoning/actions, not observations. Audit reward shortcuts.
7. Select checkpoints by independent task success at the same deployment budget,
   alongside reward audits, tool failures, regressions and cost. Growing train reward
   with flat/falling dev success is not promotion. Retain replay coverage when changing
   task sampling. Expand data only after demonstrating transfer; judge compatibility
   and GPU cost separately from the choice of RL optimizer.

All counts above are proposed starting budgets, not copied paper hyperparameters or
new limits on the currently running selection. A real run still needs registration,
resource measurements and the existing compatibility/export checks below.

## Compatibility and export gate

Test the allowed base lineage, tokenizer/chat template, tool serialization, tensor names
and competition adapter application before expensive training. A float/NF4 checkpoint
is not automatically identical to the scored QAT weights; record lineage and parity.
Probe tokenizer masks, optimizer step/reload, vLLM logits and actual tool calls.

An untrained sentinel is a compatibility probe: nonzero A and B on a supported projection,
deterministic multi-prompt base/adapter logits, load/drop and routing. B alone with A=0
has no effect. The organizer reported wipe fixed from wheelhouse v23; verify the exact pin.

Rank ≤128, max_loras=8, unpacked archive <3 GiB. Start with one main adapter; add an
analyzer adapter only after measured value/parity. Discover PEFT targets but export only
loader-supported modules. Do not default to lm_head/embed_tokens modules_to_save or
full fine-tuned weights. QLoRA/NF4 is a quantization-gap experiment; compare BF16/FSDP
LoRA according to measured H200 capacity and throughput.

Choose training lengths from real traces and measured serving context. README's 32768
context is not proof of L4 adapter headroom; 64k is not the default. Compare segmentation,
compaction and shorter student-compatible traces. Packed tasks need attention isolation.
Apply loss to student assistant/actions, not tool observations, gold text or reward strings.
Verify token-level masks and truncation boundaries before training.

## Controlled method queue

Each branch has reproduction→compatible Gemma variant→paired downstream execution
evaluation→keep/reject. Combine branches only after establishing their component value.

| Method | Data/purpose | Gate or limit |
|---|---|---|
| Verified trajectory SFT | Successful observable actions and source-consistent explanations | Assistant/action masks, valid tools, no withheld labels |
| Skill/action SFT, Kimi-Dev | Localize, edit, diagnose tests and reflect | Short episodes must transfer to the full loop |
| Long-horizon SFT, SWE-Master | Whole verified trajectories | Student context and policy gap |
| Rejection sampling/iterative SFT | Student rollouts→verifier→accepted winners | Equal rollout cost; avoid only easy-task selection |
| DPO | Comparable-context verified chosen/rejected pairs | Divergent contexts and long failures create noisy credit |
| KTO | Reliable binary labels without pairs | Failure does not label every action wrong; censor env failures |
| GRPO/RLVR | Student on-policy groups with terminal execution reward | Stable environments, reward variance and tool masks |
| RLOO/PPO | Policy-gradient controls | Reference/value/memory costs; PPO is on-policy |
| DAPO/GSPO | Dynamic sampling/clipping or sequence importance | Different source tasks/architectures; local benefit unproven |
| Student-on-policy distillation | Teacher guidance at actual student states | Observable-state consistency; API logprobs may be unavailable |
| PivotOPD | Pivotal-error prevention and short recovery continuations | Exact reverse/forward KL requires distributions; avoid recovery forgetting |
| Privileged Self-Practice | Privileged hints in sampler, ordinary outcome GRPO | Hints absent at inference; compare naive imitation |
| SWE-MILE | Navigation/verification milestones and shadow probes | Isolated training-only verifier access |
| One-to-More/More-to-One | Category experts, RRE and MOPD consolidation | Consolidate one compatible student; category regression/cost controls |
| Hindsight Hint Distillation | Scaffold failed-rollout repair | Compare PSP; hinted learning is method-dependent |
| Socratic-SWE | Trace-derived skills and targeted curriculum | Executable task quality, diversity and repo separation |
| Self-Play SWE-RL/SWE-smith | Verified synthetic bugs/tasks | Real-task controls and held-out repo families |
| SWE-World surrogate | Cheaper rollout ranking/filtering | Real execution still assigns labels/rewards |
| SWE-RL patch similarity | Auxiliary research control | Never replaces execution; implementation license review |

P0 after gates: verified SFT baseline, iterative student-rollout/recovery data, then
recovery distillation versus outcome RL. Preferences/process credit are controlled
alternatives. Expert consolidation, surrogates and self-play enter when evidence and
remaining budget justify them. Comprehensive research does not mean blindly composing
every expensive algorithm.

## Student-on-policy recovery

Perfect teacher paths underrepresent student mistakes. Preserve student version,
prefix, repository state and visible observations. Teacher repair starts from a clone
of that state, not a solved checkout. Targets must be justified by observable evidence.
Explicitly separate privileged sampling hints from the unhinted student policy.

PivotOPD uses preventive reverse-KL, recovery forward-KL and subsequent RL.
API-only recovery SFT approximates part of the mechanism; it is not exact OPD without
distributions. PSP reports harm from naive privileged imitation in its setups; compare
hint-sampler versus hint-stripped imitation rather than generalize to all distillation.
Measure corrected errors, coverage, unseen-task resolution, regressions and cost.
Compare recovery-aware SFT to equal-token ordinary SFT.

## Reward and credit

Terminal reward is required test success in a fresh verifier sandbox. Agent-controlled
tests/config, fake PASS, skipped tests, diff similarity, short patches and near-success
cannot earn positive solve reward. Prefer hard caps/Pareto analysis to unconditional
time/tool penalties that can encourage premature submission.

Audit optional process shaping for farming and hacking: file exposure alone is weak;
redundant actions cannot earn unlimited reward. Shadow probes stay isolated from agent
observations. Terminal success remains the anchor. Censor environment failures for
preference/RL learning with explicit rates, while primary evaluation still includes them.

## Infrastructure, budgets and stop rules

Candidates: TRL/PEFT for SFT/preferences; rllm/DeepSWE, SWE-Master, verl/SkyRL for
execution RL. Exact Gemma 4 templates/FSDP/LoRA support is unverified in the pinned
versions. Measure H200 topology, tokens/s, batch/memory, rollout throughput, accepted
success/hour, queue/GPU utilization and checkpoint cost.

Preregister learning-rate/rank/length/group-size budgets on development pools.
Preregister checkpoint choice and the permitted feedback protocol; retain the baseline adapter.
Do not prescribe length/rank ladders or a compulsory SFT→DPO→KTO→RL chain.
If RL infrastructure misses its resource/time stop rule, retain verified iterative SFT
or justified preferences. Troubleshooting never consumes final.

Last gate: exact QAT+LoRA L4 replay versus the best validated prompt-only configuration, identical tasks/seeds/caps,
paired external_selection, reserve and artifact size. Freeze finalists, then one final
audit. Training reward improvement alone does not pass.
