# 406 — Exact-token online RLOO from pi1

## Registered before run

Train a fresh candidate from the original RFT pi1 on Andrey's unchanged1752 training
tasks, retaining his113 RFT exclusions and TUNE159 development validation. The
human explicitly authorized launch after the bounded NativeSandbox integration gate.
The complete frozen plan is in [run.json](run.json). Pre-entry revision2 retains
the first planned registration/configuration with hashes on the node. It fixes
collection result identity when a zero-variance batch leaves policy weights unchanged.
The initial32 native attempts had uniform outcomes within every task, so their
correct RLOO gradient was zero; they are preserved as technical observations. The
optimizer gate uses a new source-only seeded cohort rather than relabeling outcomes.

This bundles exact sampled IDs/behavior probabilities, capped token importance
correction, fixed-length raw RLOO and fresh collection after each optimizer step.
Sampling is explicitly T0.7/top_p1/top_k-1 with neutral server defaults. It is not
an isolated comparison to405 or an exact reproduction of every SWE-Master detail.

One epoch has7008 fresh attempts in110 source-shuffled16-task batches. Each valid
complete episode remains in the fixed denominator; zero reward variance gives no
policy gradient. Use at most one optimizer step per fresh batch and continue Adam.
Validation runs before training, every32 actual updates and at the final checkpoint:
at most5 fixed159-task evaluations. The smoke adapter and observations are not
training initialization/data. No old trajectories or evaluator gold enter the actor.

NativeSandbox and the frozen upstream pool remain the executor. Capture forwards
health/metrics; only process-discovery ports map to their actual upstream vLLM ports.
The original LoRA hashes/flags checks remain enabled.24 own workers use GPUs4–7;
the node-wide96-process ceiling accounts for foreign pools, which remain untouched.
All writable paths stay under /data/projects/ryzhichkin, with80GiB initial and40GiB
runtime reserves. Keep every adapter/metric and exact gzip journal; retain only the
latest completed Adam state with retirement hash receipts. No automatic restarts.

## Validity and decision

The comparison uses a contemporaneous untouched RFT baseline under the new sampling,
not the historical405 baseline. TUNE159 is adaptive development feedback, not blind
transfer. Judge complete all-task solve counts, regressions, costs and infrastructure
outcomes. Capped token correction is an explicit approximation; clipping is inactive
at the initial ratio1 of the single full-batch update. Training loss/reward is not
a quality result. No Kaggle submission or data expansion is automatic.

## Results

Planned; native integration gate and actual entry are still pending. Metrics remain
null until observed. Sources/configuration and exact ID lists are in `config/` and
`splits/`; full native journals and checkpoints stay in the registered node job.
