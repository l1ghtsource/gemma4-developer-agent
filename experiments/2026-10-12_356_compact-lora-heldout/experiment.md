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
- [ ] Full planned observations available (after the run).

## Results from artifacts

Pending.

## Failure analysis and decision

Pending.
