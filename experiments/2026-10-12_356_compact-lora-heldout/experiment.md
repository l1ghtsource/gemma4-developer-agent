# 2026-10-12_356_compact-lora-heldout — LoRA signal on held-out SWE-rebench-V2 tasks

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Design: [training README](../../src/gemma4_agent/training/README.md), section Evaluation.
Adapter: [2026-10-12_355_compact-lora-train](../2026-10-12_355_compact-lora-train/experiment.md).

## Registered before run

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | 2026-10-12_356_compact-lora-heldout / 2026-10-12 / D / evaluation |
| parent_exp | 2026-10-10_331_baseline-control360-cv2 (its submission package is the control) |
| hypothesis | The compact-v1 adapter changes how many held-out tasks Gemma resolves under the 360-second budget |
| intentional change | Candidate adds `adapters/compact-v1/` and `adapter: compact-v1` to the control package |
| split | `swe_rebench_v2_heldout_v1`: 200 tasks from 129 repositories of SWE-rebench-V2 revision `10483de…`, salt `lora-signal-heldout-v1`, at most 2 per repository; every pilot repository, cv_v2 and public repositories excluded by name; gated by the gold patch: 161 passed, 39 failed ([eval_ids.txt](splits/eval_ids.txt), [manifest](splits/manifest.json)) |
| protocol | Development signal check (`dev`); not cv_v2 and not comparable with cv_v2 scores |
| harness and budgets | Official ADK harness, Docker task containers, 360 s virtual L4, 40 tools, 60 turns, 60 s commands, context 32,768; hidden-test verification |
| serving | Two TP1 vLLM 0.19.1 servers on GPUs 6 and 7 with LoRA enabled (max_loras 8, max_lora_rank 128) for both arms at the same time |
| observations | One rollout per gate-passed task per arm, no seeds |
| analysis | Paired gains and losses; repository-cluster bootstrap of the resolved difference (2,000 replicates, seed 548); arm coverage reported, unfinished tasks rerun |

Decision rule, with `n` gate-passed tasks compared (`n` = 161 when every task finishes in both arms, so a signal needs a net gain of at least 9):

- candidate − control ≥ +5% of `n` and the 95% interval excludes zero: signal;
- within ±5% of `n`: no detectable effect;
- candidate − control ≤ −5% of `n`: the adapter hurts.

## Validity

- [x] Concrete hypothesis and intended change stated.
- [x] Development protocol; no cv_v2 or public repository is used.
- [x] Solver cannot access gold patch, test patch or hidden tests.
- [x] Both arms use identical tasks, gate, harness, budgets and servers.
- [x] Full planned observations available: 161 of 161 tasks finished in both arms.

## Results from artifacts

Both arms ran 2026-10-12 17:51–18:57 UTC on the same two LoRA-enabled servers. The
request audits show all 2,895 control requests named the base model and all 2,913
candidate requests named `compact-v1`. Report: [report.md](../../src/gemma4_agent/training/heldout-v1/report.md); observations:
[per_task.jsonl](per_task.jsonl).

| Metric | Control (exp331 package) | Candidate (+ compact-v1) | Paired |
|---|---:|---:|---|
| Resolved / n | 51 / 161 | 49 / 161 | 5 gained, 7 lost, net −2; 95% repository-cluster interval −10 to +5 |
| Timeouts (6.0 min session) | 34 | 26 | 19 control-only, 11 candidate-only |
| Other errors | 1 turns budget | 0 | |
| L4 seconds median / p90 | 194.1 / 368.5 | 189.3 / 361.8 | |
| Tool calls median | 12 | 13 | |
| Output tokens median | 5,956 | 5,336 | fewer in 95 of 161 tasks |
| Summarization requests median | 1 | 1 | |

## Failure analysis and decision

Decision `inconclusive` under the registered rule: net −2 of 161 is within ±5% of `n` and
the interval includes zero, so the adapter has no detectable effect on resolved tasks and
is not a submission candidate. The interval rules out a gain larger than about 5 tasks
(3%) at this sample size.

Not registered before the run: the request audits show the adapter stopped thinking
before text-only replies. With the adapter, 1 of 138 final replies and 6 of 144
compaction summaries carried reasoning, against 131 of 131 and 116 of 130 without it;
median summary length fell from 781 to 312 tokens. Tool-call turns kept their reasoning
in both arms. This is consistent with the training objective, though no ablation
isolates it: the chat template does not render the reasoning of summaries and text-only
replies, so those spans were trained from their first visible token, where the model at
inference opens its thought channel
([audit](../../src/gemma4_agent/training/heldout-v1/reasoning-audit.json)). It likely
explains much of the lower output-token count (fewer on 95 of 161 tasks, sign test p =
0.027, median −219) and possibly the fewer timeouts (11 against 19 discordant tasks, p =
0.20). These are four post-hoc sign tests on tasks clustered in repositories; 0.027 is
not significant after a Bonferroni correction (0.11). The 12 changed outcomes are spread
over 11 repositories with no common failure pattern; 9 of them finished without a
timeout in both arms.

Limitations: one rollout per task and arm; held-out tasks come from the same dataset as
the training data, so the result is not comparable with cv_v2; LoRA serving on L4 was
not measured. Next: any further training on these traces must first exclude or render
the thought of summary and final-reply spans; per the training README, more data or a
stronger teacher comes before more training.
