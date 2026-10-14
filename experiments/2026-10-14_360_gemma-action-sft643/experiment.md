# Old action-trajectory SFT baseline

Train one preregistered epoch on all independently audited old358 compressed action records. No reasoning targets; source collection stopped at977/1000. Preserve masks without truncation or packing and reject evaluation owner-family overlap. Use QAT-dequantized BF16 Gemma, Transformers5.13.1, TRL1.15.0, rank16/alpha32, LR1e-4, effective batch16 and shared-KV-safe module targets.

Actual optimizer/export, adapted vLLM tool calls and longest-four-sequence four-GPU DDP gates precede training. Matched60 no-LoRA and final-epoch external317 comparisons follow separate registration. No SWE gain is claimed before execution.
