# 407 — Base Gemma versus final RFT+RL, five repeats

Compare original scored QAT Gemma without an adapter against the last RL406
checkpoint after104 updates, explicitly fixed by the human rather than selected
from repeated development results. The frozen plan is in [run.json](run.json).
Keep the same159 Andrey TUNE tasks, prompts, tools, context, T0.7/top_p1 and native
budgets. Five new stochastic repeats per arm give1590 observations on159 unique
tasks. Do not reuse prior validation draws, repair tasks, train or submit to Kaggle.

Both agents use the same four servers and existing NativeSandbox fair pool. The
base agent selects the original base model ID with no adapter; the final agent
selects the exact exported LoRA. Both therefore share serving resources and LoRA-
enabled server flags. This is a matched native comparison, not exact no-LoRA Kaggle
server-flag parity or real L4 certification. The native manifest must report role
none for base and the correct adapter hash for final. Alternate argument order by
replicate; actor RNG remains unseeded and is not paired across arms.

Report average pass@1, per-repeat scores and SD, and95% nested bootstrap intervals
for each arm and their difference. Resample repository/base-commit clusters jointly
across arms and independent arm replicate indices within each sampled cluster.
Repeats do not increase the number of independent task environments. Keep all
infrastructure outcomes in the planned denominator and preserve their native labels.
This adaptively used development set does not establish blind generalization.

Local4012 tests passed with16 skips. New statistical tests cover known intervals,
complete denominators, missing/duplicate/changed records and independent-arm RNG.
A Linux synthetic statistics control and no-adapter manifest check passed without
model or task execution. The owner entered once2026-11-04T09:07:09.736014Z, PID1662381/start135264816.
Initial base-weight identity preflight passed; serving warmup completed and the first
native pool created both manifests with the required roles none/adapter. Results
remain null until all planned observations close.
