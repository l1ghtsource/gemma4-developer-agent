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

Pending.

## Failure analysis and decision

Pending.
