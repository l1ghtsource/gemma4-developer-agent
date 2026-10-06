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

No research experiments have run yet. Add a planned row when a baseline or method
comparison starts; update that row with its completed metrics and decision.
Technical preparation is described in [startup.md](../skills/gemma4-developer-agent/startup.md).

## Frozen split

[cv_v1](_splits/cv_v1/README.md): dev75 / selection27 / final27, with smoke13 inside dev.
IDs and hashes are unchanged. External executable validation is not built.
The append-only final access log retains public metadata exposure and earlier
user-authorized all129 environment audits. Those records are not research experiments.
Local-final blindness remains qualified; independent external_blind confirmation is required.
