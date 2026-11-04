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
native pool created both manifests with the required roles none/adapter. All observations have now closed; the completed results follow below.

## Results

All1590 observations closed2026-11-04T13:07:19.715074Z, about4hours after entry.
Base solved54,50,53,50,55 out of159; the final RFT+RL solved52,56,55,53,56.
Mean pass@1 was32.96% for base (95% interval26.04–39.87%) and34.21% for final
(27.30–41.26%). The paired-task difference was+1.26 percentage points, with95%
interval−1.51 to+4.03 percentage points. The interval includes0: the point estimate
is positive but this comparison does not establish an advantage. These are the
preregistered nested bootstrap intervals, not independent795-task estimates.

The outcome audit verified all ten native result files against the1590 exported
verdicts, frozen metadata/source/configuration, both model roles and common limits.
All139 nonempty native error fields were ordinary declared budget failures:
base69session timeouts,2tool budgets,1turn budget; final65session timeouts and2tool
budgets. They remain non-successes in the planned denominator. No outcome was
retried or removed. Scientific cost auditing remains pending; the outcome audit did
not execute models or task programs and does not certify independent task correctness.
No competition submission or additional training followed from this comparison.

Full results and unit definitions are in [metrics.json](metrics.json),
[per_task.jsonl](per_task.jsonl) and [the audit](artifacts/outcome-audit.json).
