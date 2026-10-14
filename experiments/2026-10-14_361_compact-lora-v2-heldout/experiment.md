# 2026-10-14_361_compact-lora-v2-heldout — fixed-mask LoRA on held-out SWE-rebench-V2 tasks

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Design: [training README](../../src/gemma4_agent/training/README.md), section Evaluation.
Adapter: [360](../2026-10-14_360_compact-lora-v2-train/experiment.md). Parent evaluation:
[356](../2026-10-12_356_compact-lora-heldout/experiment.md).

## Registered before run

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | 2026-10-14_361_compact-lora-v2-heldout / 2026-10-14 / D / evaluation |
| hypothesis | The compact-v2 adapter changes how many held-out tasks Gemma resolves under the 360-second budget |
| arms | Control: the exp331 package, run again; candidate: the same package with `adapters/compact-v2/` and `adapter: compact-v2` |
| split | The 161 gate-passed tasks of 356 ([eval_ids.txt](splits/eval_ids.txt)); gate results copied, not rerun |
| harness, budgets, serving | As 356: official ADK harness, Docker task containers, 360 s virtual L4, 40 tools, 60 turns, 60 s commands, context 32,768; two TP1 vLLM 0.19.1 servers on GPUs 6 and 7 with LoRA enabled for both arms, which run at the same time |
| decision rule | As 356, with `n` = 161: net ≥ +9 and the 95% repository-cluster interval excluding zero is a signal; within ±5% of `n` no detectable effect; net ≤ −9 hurts |
| registered secondary checks | (1) Share of text-only final replies and of compaction summaries that carry reasoning, per arm; the mask fix counts as effective if each candidate share is at least 80% of the control share. (2) This control against the 356 control on the same tasks, as run-to-run noise. (3) The candidate against the 356 compact-v1 arm, descriptive only |

## Results from artifacts

Both arms ran 2026-10-14 16:38–17:45 UTC on the same two LoRA-enabled servers; the request
audits show all 2,998 control requests named the base model and all 2,915 candidate
requests named `compact-v2`. Report:
[report.md](../../src/gemma4_agent/training/heldout-v2/report.md); observations:
[per_task.jsonl](per_task.jsonl).

| Metric | Control (exp331 package) | Candidate (+ compact-v2) | Paired |
|---|---:|---:|---|
| Resolved / n | 54 / 161 | 51 / 161 | 6 gained, 9 lost, net −3; 95% repository-cluster interval −11 to +5 |
| Timeouts (6.0 min session) | 31 | 27 | 14 control-only, 10 candidate-only |
| L4 seconds median | 209.9 | 191.2 | |
| Tool calls median | 14 | 12 | |
| Output tokens median | 6,131 | 5,615 | fewer in 100 of 161 tasks |

Registered secondary checks:

| Check | Result |
|---|---|
| Reasoning before text replies ([audit](../../src/gemma4_agent/training/heldout-v2/reasoning-audit.json)) | Final replies 135 of 135 vs control 132 of 132; compaction summaries 132 of 132 vs 120 of 136. Both candidate shares are at least 80% of the control's: passed (356 with compact-v1: 1 of 138 and 6 of 144) |
| Run-to-run noise: this control vs the 356 control | 54 vs 51 resolved; 8 gained, 5 lost, net +3; interval −4 to +10 ([control-noise.json](../../src/gemma4_agent/training/heldout-v2/control-noise.json)) |
| compact-v2 vs the 356 compact-v1 arm (descriptive) | 51 vs 49 resolved; net +2; interval −6 to +10 ([v1-vs-v2.json](../../src/gemma4_agent/training/heldout-v2/v1-vs-v2.json)) |

## Failure analysis and decision

Decision `inconclusive` under the registered rule: net −3 of 161 is within ±5% of `n` and
the interval includes zero, so compact-v2 has no detectable effect on resolved tasks and is
not a submission candidate. The two control runs differ by 3 tasks in the other direction,
so differences of this size are run-to-run noise with one rollout per task.

The mask fix worked: the adapter now reasons before every final reply and summary. Not
registered: it still writes shorter thoughts on tool-call turns (median 114 against 153
characters) and fewer output tokens per task (100 of 161 tasks, sign test p = 0.003);
timeouts do not differ (10 against 14 discordant tasks, p = 0.54). The pilot-v2 traces teach
Gemma to think more briefly, not to solve more tasks.

Limitations: one rollout per task and arm; held-out tasks come from the same dataset as the
training data, so the result is not comparable with cv_v2; LoRA serving on L4 was not
measured. Next: more data or a stronger teacher before more training on these traces.
