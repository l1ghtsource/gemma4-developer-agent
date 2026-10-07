# 2026-10-07_002_no-lora-selection — no-LoRA selection baseline

Parent: [2026-10-06_001_no-lora-sample](../2026-10-06_001_no-lora-sample/experiment.md). Protocol: cv_v1 selection.

## Registered before run

Measure the unchanged Andrey-derived no-LoRA candidate on all 27 frozen selection tasks. One unseeded replicate; no RNG pairing or improvement claim. Prompt, tools, sampling, budgets, model, Docker image and scoring policy match the dev baseline. The wrapper adds closed output handling.

Registration and frozen hashes: [run.json](run.json). Aggregate lifecycle/results: [metrics.json](metrics.json). All planned tasks remain in the primary denominator; the pre-run health mask provides a secondary aggregate diagnostic.

## Feedback and decision

Budget: one candidate, 27 observations. Per-task rows, agent messages, patches, verifier labels, health flags and detailed logs remain in ignored node-local `.runtime/closed-selection/`. Only aggregate feedback is published. Final27 is excluded. Stop on input, serving or sampling drift. Decision remains pending until the complete batch.
