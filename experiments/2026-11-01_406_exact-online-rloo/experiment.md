# 406 — Exact-token online RLOO from pi1

## Registered before run

Train a fresh candidate from the original RFT pi1 on Andrey's unchanged1752 training
tasks, retaining his113 RFT exclusions and TUNE159 development validation. The
human explicitly authorized launch after the bounded NativeSandbox integration gate.
The complete frozen plan is in [run.json](run.json). Pre-entry revisions2–3 retain
the first planned registration/configuration with hashes on the node. It fixes
collection result identity when a zero-variance batch leaves policy weights unchanged.
The initial32 native attempts had uniform outcomes within every task, so their
correct RLOO gradient was zero; they are preserved as technical observations. The
optimizer gate uses a new source-only seeded cohort rather than relabeling outcomes.
Revision3 evaluates the same capped weight stably in log space, retaining ordinary-range
value/gradient equality, and adds a synthetic32k CUDA capacity check. Its weights
never initialize the research run.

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
a quality result. Auxiliary context-summary generations remain observation-masked
although they share the served adapter; this is an actor-only objective rather than
a full joint gradient through summarization. No Kaggle submission or data expansion
is automatic.

## Results

Native integration passed:96 attempts,39pass/57fail, no infrastructure outcomes;
one genuine four-rank update exported/reloaded a single rank16 LoRA. Independent
exact-token/mask auditing and56 Linux CPU tests passed. A separate synthetic32k
forward/backward capacity check passed with more than4GiB allocated-memory headroom.
These are technical proofs, not an RL quality gain. The full owner entered once at
2026-11-01T10:12:59.779787Z, PID2116836/start109741456, under revision3. It begins
with the contemporaneous RFT baseline, followed automatically by fresh online RL.
The first validation after32 actual updates solved53/159, versus the contemporaneous
original RFT baseline51/159. This single stochastic development draw does not establish
a quality gain. The human explicitly requested exploratory Kaggle submission of this
checkpoint on2026-11-02; the ongoing training continues independently. Sources/configuration and exact ID lists are in `config/` and
`splits/`; full native journals and checkpoints stay in the registered node job.

The user-requested step32 checkpoint submission was accepted once on2026-11-02:
Kaggle57917388, notebook `l1ghtsource/gemma4-rl406-step32-submit` version1,
checkpoint `2fe0aa4d8b0e27b792fbbd99b5839a94ef4842b9bfe00876148be40ea4cc990a`.
The exact validated actor files compiled under the official environment and all
archive hashes passed in the private Kaggle notebook. The package preserves its
validated YAML; equivalence to native neutral server generation defaults is not
established for the Kaggle scorer. This exploratory submission does not stop the
main RL run or establish a gain. Submission status and score are in metrics.json.

The second validation after64 updates solved56/159. On2026-11-03 the human requested
submission of that checkpoint, `7e220655554e5ad47576b2c95070b9c3a5b46394a90341cc0a5aa884c82bddc5`.
The six-file package compiled and passed every content hash in Kaggle notebook
`l1ghtsource/gemma4-rl406-step64-submit` version1. Two submission calls returned
HTTP400 without creating a new submission. The second response explicitly states
that the team already has one pending submission and must wait for scoring to finish.
The daily submission slot was available; the blocker is pending step32 submission57917388.
The step64 package was ready but unaccepted at that point; no automatic
retry was scheduled. The ongoing RL training is unaffected.

Training and final validation closed2026-11-04T08:12:34.092486Z after110 task batches
and104 optimizer updates. The step96 validation solved57/159; the final step104
validation solved56/159. The full scientific cost/mask/export and paired-quality
audit remains pending; these saved producer results do not establish a gain.
The step32 Kaggle submission completed with public score0.17. After its pending
blocker cleared, the still-authorized step64 submission was accepted once as
Kaggle57977659, before the human stop message arrived. No further submissions are
authorized until a new direct instruction. All prior failures and receipts remain
in the ignored diagnostics.

On2026-11-04 the human explicitly requested preparation of the last checkpoint
for manual submission. The step104 final checkpoint, not step96 development selection,
was packaged from the exact final validated actor. Its private Kaggle notebook
[`l1ghtsource/gemma4-rl406-final104-manual-submit`](https://www.kaggle.com/code/l1ghtsource/gemma4-rl406-final104-manual-submit)
version1 completed and verified all six file hashes before producing `submission.zip`.
No competition submission call was made for this final package; the human will submit
manually. The initially planned notebook slug was resolved to the authoritative
Kaggle title-derived slug without another push. Package identity and readiness
are recorded in metrics.json.
