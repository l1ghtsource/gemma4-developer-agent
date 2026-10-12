# 2026-10-12_355_compact-lora-train — LoRA on compact Gemma traces

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Design: [training README](../../src/gemma4_agent/training/README.md). Evaluation:
[2026-10-12_356_compact-lora-heldout](../2026-10-12_356_compact-lora-heldout/experiment.md).

## Registered before run

Registered after the run started (2026-10-12T12:11Z); every setting below was fixed in
the training README (commit 6aa0374) before execution.

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | 2026-10-12_355_compact-lora-train / 2026-10-12 / D / training |
| hypothesis | The pilot-v2 compact traces change what Gemma solves under the 360-second budget; tested in experiment 356 |
| intentional change | One LoRA adapter `compact-v1`; harness, prompts and budgets unchanged |
| data | pilot-v2 export, SHA-256 `613157…b2ae`: 217 rows (163 agent, 54 summary), 109 accepted trajectories, 83 repositories; cv_v2 and public repositories excluded by name |
| model | `gemma-4-31b-it-qat-w4a16-ct`, dequantized to bfloat16 at load; parity-checked against vLLM |
| objective | Cross-entropy on generated tokens only, as the model's chat template renders them; soft-cap 30 |
| hyperparameters | rank 16, alpha 32, dropout 0.05, seven language-model projections, 3 epochs, lr 1e-4 cosine with 5% warmup, 8 rows per step (84 steps), seed 20261012 |
| environment / hardware | `runtime/training.lock` (torch 2.10.0+cu128, transformers 5.13.1, PEFT 0.20.0); two H100 (GPUs 6 and 7), layers split, 6 GB kept free per GPU |
| checkpoint rule | The epoch-3 adapter is the candidate; no checkpoint is chosen by an evaluation result |

`run.json` is the full snapshot; the adapter config goes to `config/` after training.

## Pre-training checks

| Check | Result |
|---|---|
| Rendering and masks | 217 of 217 rows used, 0 skipped; 455,858 trained tokens; sequence median 9,256 / max 18,007 tokens; trained tokens per row median 1,573 / max 8,810 |
| Parity, dequantized HF vs QAT vLLM | 509 of 512 greedy tokens agree (0.9941, threshold 0.99); mean abs log-prob difference 0.0060 (threshold 0.05) |
| Loss and gradients | Sliced loss 0.5415 vs the model's own loss 0.5437 on one row (bf16 vs fp32 soft-cap); gradients on all 820 LoRA tensors; 122.4 M trainable parameters, none outside the language model |
| Memory | Longest row: 50.5 / 67.3 GiB reserved on GPUs 6 / 7, 86 s forward and backward |

## Results from artifacts

| Metric | Value |
|---|---|
| Steps / wall time | 84 optimizer steps, 3 × 88 min (86 trained tokens/s, 2.08 M sequence tokens per epoch) |
| Mean step loss by epoch | 0.230, 0.156, 0.125; first step 0.175, last 0.143 (a one-row step) |
| GPU memory in training | 59,470 / 69,660 MiB (58.1 / 68.0 GiB) used on GPUs 6 / 7 |
| Adapter | epoch 3, 489,840,816 bytes (fp32), rank 16, 410 modules; competition checks pass ([config](config/adapter_config.json)) |
| Zero adapter | The zeroed copy (`adapter_model.safetensors` SHA-256 `3d5df94e…`), served as `compact-v1`, gives greedy completions identical to the base model on 8 of 8 prompts |
| vLLM KV cache per H100 at fraction 0.90 | 54,416 tokens without LoRA, 54,144 with LoRA (`max_loras` 8, `max_lora_rank` 128): −0.5% |
| Format on 3 dataset tasks | Parsed tool calls of the reference kind, no raw markers, no empty turns ([format check](../../src/gemma4_agent/training/compact-v1/format-check.json)) |

Logs: [train_log.jsonl](../../src/gemma4_agent/training/compact-v1/train_log.jsonl); checks: [parity](../../src/gemma4_agent/training/compact-v1/parity.json),
[zero adapter](../../src/gemma4_agent/training/compact-v1/zero-check.json). Loss is not evidence of a solve-rate gain.
The KV-cache cost on L4 hardware is not measured.

## Failure analysis and decision

Training finished as planned. Two properties of the run matter for reuse:

- The objective trains summaries and text-only final replies from their first visible
  token, because the chat template does not render their reasoning. At inference the
  model opens its thought channel at that position, so these spans teach it to skip
  thinking. Experiment 356 measured the result: with the adapter, 1 of 138 final replies
  and 6 of 144 summaries carried reasoning, against 131 of 131 and 116 of 130 without it.
  Any next run should exclude or explicitly render the thought for these spans.
- The cosine schedule starts warmup at learning rate 0, so step 1 changed nothing, and
  each epoch's last step is a single row whose gradient is scaled by 1/8.

Decision `inconclusive`, together with experiment 356: no detectable effect on resolved
tasks; the adapter is not a submission candidate.
