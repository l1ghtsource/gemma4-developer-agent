# Audited Gemma trajectory SFT

This component implements the user-authorized old358 action-only baseline using
Transformers5.13.1, TRL1.15.0, PEFT0.21.2 and Torch2.10.0+cu128 on Linux Python3.12.
Authoring/tests use the repository's Python3.13 uv environment; optional dependencies
are declared in pyproject.toml and uv.lock. The Linux runtime reads the pinned existing
training stack and our separately hashed TRL wheel overlay without changing another
user's environment.

The old-data adapter is rejected after its completed matched evaluation. The active
[research gate](../../../about_task/gpt_research/deep-research-report.md#current-completion-status)
now requires qualified natural reasoning trajectories before further SFT. Preserve
the old data, masks, checkpoints and evaluation evidence; do not restart this run.

`scripts.training.sft prepare` requires an independently audited JSONL and its hash.
It rejects inconsistent labels, empty targets, truncation, duplicate identities and
external317 ID/repository/owner overlap. The output retains exact input_ids and labels;
all tool observations stay context with label -100. Packing and template rewriting
are disabled. The source campaign's incomplete denominator remains explicit.

`scripts.training.sft train --config ...` uses SFTTrainer with a pretokenized Dataset,
an explicit padding/mask collator and accumulated global target-token normalization.
The custom loss computes only supervised positions in checkpointed vocabulary chunks,
preserving the pinned Gemma BF16 logit softcap before FP32 cross entropy. Actual dense
CE/gradient and sliding-SDPA parity tests supplement the real optimizer/serving gates.
This is ordinary SFT, not process RL or reasoning distillation.

The frozen base is the scored W4A16 QAT checkpoint dequantized to BF16 at load. Plain
linear execution replaces only already-decompressed compressed-tensors state. LoRA
uses language q/v/o, MLP gate/up/down and sliding-attention k projections; full-attention
k is excluded because that Gemma implementation shares K/V while vLLM adapter routing
does not apply the same delta to both. Vision, embeddings and lm_head are frozen.
FP32 adapters train with AdamW and export to loader-compatible BF16 PEFT safetensors.

`scripts.training.campaign --plan ...` verifies frozen source, waits for the explicitly
allocated GPUs, then runs optimizer/export, actual vLLM log-probability/tool-call and
four-GPU longest-sequence gates before registering full training. It never stops other
GPU users, resumes old collection or overwrites a completed run. A failed gate retains
its source and evidence; changed code requires a fresh registration.

`scripts.training.evaluate --plan ...` runs the sole final epoch and a contemporaneous
unchanged331 no-LoRA package on a fixed label-free60-task external317 subset. The
official YAML adapter declaration and discovered manifest route the adapter through
the same evaluator and HTTP audit; all original prompts, sampling, tools, compaction,
360-second virtual L4 accounting and32K context remain paired. Native correctness and
the7200-second reserve remain required; neither H200 speed nor loss reduction proves
deployment compliance or student SWE improvement. A60-task result does not substitute
for complete317 confirmation. The validation protocol is owned by
[cv_v2](../../../skills/gemma4-developer-agent/validation.md).
