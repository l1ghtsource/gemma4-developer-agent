# Gemma post-training

## Exact-token online RL

`scripts.training.rl` is the new implementation requested on2026-11-01. It preserves
the old405 sources and checkpoints. Preparation copies the native evaluator into an
independent data-backed runtime; it never overlays the maintained node checkout or
edits Andrey's assets. Task execution continues through the existing NativeSandbox.

The capture proxy requests actual prompt/output token IDs and selected-token
`processed_logprobs` from vLLM. The server must be launched with
`--logprobs-mode processed_logprobs`; this includes temperature and sampling
processors. This profile explicitly sends T0.7, top_p1.0, top_k=-1 and neutral
penalties, overriding checkpoint generation defaults rather than inheriting them.
The native server also uses `--generation-config vllm` so direct validation requests
receive neutral server defaults instead of silently inheriting top_k64.
Missing IDs, misaligned probabilities, unknown responses and changed policy identity
stop admission. The capture transport forwards health and metrics without changing
them. The unchanged native pool maps proxy ports to actual upstream `/proc`
identities for its existing LoRA/hash/flag checks; these checks are not disabled.
The raw request/response and costs remain available. New sampling
is an explicit protocol change: it requires a contemporaneous baseline, not a causal
comparison against405's top_p0.95 results.

`rl_rollout.py` and `rl_batch.py` use each actual prompt and generated suffix directly.
There is no chat-template reconstruction, path normalization, added EOS or SFT
eligibility filtering. All sampled actor reasoning/actions receive the episode's
terminal RLOO advantage. Tool observations and summaries stay context-only. Whole
groups affected by infrastructure failures are censored; valid zero-variance groups
are retained as no-update observations, not bad-task labels. Oversized exact turns
are refused before model loading; no evidence is truncated.
Zero-advantage groups stay in the fixed episode denominator even when their zero
gradient does not require a forward pass; filtering cannot rescale the other groups.
Each collection owns distinct native result paths even when the policy is unchanged.

`rl_objective.py` implements decoupled token-TIS PPO. Its PPO ratio uses current versus
frozen pre-update training scores. A separate detached ratio of pre-update training
probability to actual behavior probability corrects the rollout/training gap, capped
at2 as an explicit variance-control approximation. It logs the gap, capped share and
effective sample size. This capped token correction is not unbiased full-trajectory
importance sampling. The objective uses raw leave-one-out advantages, clip0.2/0.28,
and a fixed32768-token normalization per complete evaluated episode. It has no
reward-standard-deviation normalization, negative-mass balancing, CE anchor or KL
penalty. Because there is one full-batch optimizer step, the old/current ratio starts
at1 and PPO clipping is inactive in that step; no benefit from repeated PPO epochs
or clipping is claimed. See the [source comparison](../../../skills/gemma4-developer-agent/training.md).

`rl_online.py` collects at most16task groups before one optimizer update, exports the
single existing LoRA, verifies serving reload, and collects the next batch from the
new checkpoint. `rl_trainer.py` accumulates the globally normalized loss across exact
turns, sums gradients across allocated ranks and refuses nonfinite updates/exports.
Adam state is preserved and bound to the corresponding exported policy between
iterations. Full-run captures use lossless gzip, and each exact batch is stored once.
The default retention policy keeps the latest completed Adam state and retires its
predecessor only after a verified successor export, retaining its size/hash receipt.
All adapters and metrics remain available; external initialization states are read-only.
Base weights remain frozen. The native binding evaluates the same
TUNE159 before updates and every8updates, plus the final updated checkpoint.

Prepare from an immutable native source/plan and the original RFT checkpoint:

```bash
uv run --locked python -m scripts.training.rl prepare \
  --source /data/projects/ryzhichkin/<frozen-native-source> \
  --native-plan /data/projects/ryzhichkin/<prepared405-plan.json> \
  --checkpoint /data/projects/ryzhichkin/<original-rft-adapter> \
  --base /data/projects/a_akifev/gemma4-agent/models/gemma-4-31b-it-qat-w4a16-ct \
  --output /data/projects/ryzhichkin/<new-job> \
  --project-root /data/projects/ryzhichkin/<new-source-snapshot> \
  --workspace /data/projects/ryzhichkin --iterations 4 --tasks-per-update 8
```

After actual token/logprob and optimizer/export smoke checks, register the new
scientific protocol before invoking `python -m scripts.training.rl online --config
<new-job>/config.json` with the pinned Linux controller environment. Preparation alone
does not establish readiness or quality. The configuration preserves1752 original
train tasks,113 inherited RFT exclusions and TUNE159; expanding data needs a separate
registration. Native workers are capped at24; `max_total_node_evals` is a separate
registered node-wide ceiling and must account for concurrent foreign pools.
GPU4–7 and all writable native/cache/IPC paths are explicit. Failures
retain their logs and completed observations; there is no automatic restart.

## Historical405 implementation

`on_policy.py` computes binary-outcome RLOO advantages for fresh attempts from one
identified policy. Duplicate/off-policy/ungraded attempts are refused; infrastructure
failures are censored. Groups need four evaluated attempts and mixed rewards. Task
IDs and owner families remain isolated from validation. This is data preparation,
not a trainer, execution verifier or evidence of downstream improvement.

The2026-10-31 RFT-initialized RL experiment reuses a frozen copy of Andrey's native
evaluator, journal encoder and PPO trainer in an ignored operational runtime. It
records that trainer's BF16/reference and nucleus-sampling approximations separately
from the repository's historical SFT implementation below. See the current
[training workflow](../../../skills/gemma4-developer-agent/training.md).

`storage.py` validates resolved working paths under the allocated workspace, actual
write access, free bytes/inodes and Linux Unix-socket path length. It checks each
actual target, including symlinks. The operational RL controller uses data-backed
native/temp/cache directories,80GiB prelaunch capacity and a40GiB runtime reserve.
It preserves stopped observations rather than retrying them after relocation.

## Historical audited trajectory SFT

This component implements the user-authorized old358 action-only baseline using
Transformers5.13.1, TRL1.15.0, PEFT0.21.2 and Torch2.10.0+cu128 on Linux Python3.12.
Authoring/tests use the repository's Python3.13 uv environment; optional dependencies
are declared in pyproject.toml and uv.lock. The Linux runtime reads the pinned existing
training stack and our separately hashed TRL wheel overlay without changing another
user's environment.

The old-data adapter is rejected after its completed matched evaluation. The active
[research gate](../../../about_task/gpt_research/deep-research-report.md#current-completion-status)
records the current human-authorized work; this historical adapter is not reused. Preserve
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
