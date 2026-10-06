# Experiments

Use the [contract](../skills/gemma4-developer-agent/experiments.md),
[template](../skills/gemma4-developer-agent/experiment-template.md), and
[validation](../skills/gemma4-developer-agent/validation.md).

Each experiment tests a stated idea with a declared budget and measured outcomes.
Examples: a baseline evaluation, harness or prompt comparison, training objective,
teacher comparison, or data-selection method. Register before execution and retain
exact inputs, complete results and unsuccessful comparisons.

Smoke/debug checks, installation, dependency resolution, model downloads and
gold-patch audits belong in ignored `.runtime/diagnostics/`. They never enter this
index. Unit tests and documentation checks also do not create experiments.

| Protocol | Purpose |
|---|---|
| dev/external_dev | Method development and ablations |
| selection/external_selection | Limited aggregate candidate/checkpoint choice |
| final_holdout/external_blind | One final paired audit after configuration freeze |
| none | Training or a data-method comparison without an execution score |

## Run index

Registered research evaluations are listed below. Partial runs cannot establish gains.
Setup and environment differences are in the [runtime guide](../runtime/README.md).

| Experiment | Protocol | Observations | Status | Decision |
|---|---|---:|---|---|

The user-stopped organizer sample is retained in ignored `.runtime/stopped-runs/`.
The active baseline is the [no-LoRA sample](../submissions/README.md).
Its results cannot reuse the stopped sample's rows.

## Frozen split

[cv_v1](_splits/cv_v1/README.md): dev75 / selection27 / final27, with smoke13 inside dev.
IDs and hashes are unchanged. External executable validation is not built.
The append-only final access log retains public metadata exposure and earlier
user-authorized all129 environment audits. Those records are not research experiments.
Local-final blindness remains qualified; independent external_blind confirmation is required.
