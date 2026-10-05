# Experiments

Canonical [format](../skills/gemma4-developer-agent/experiments.md),
[template](../skills/gemma4-developer-agent/experiment-template.md),
[validation](../skills/gemma4-developer-agent/validation.md).

One folder per registered run: YYYY-MM-DD_NNN_short-slug. Preserve config/version/hash
snapshots, exact IDs, raw logs, per-task/item outcomes and derived metrics.
Order: A harness→B prompts→C mining/teacher trajectories→D training. **No early SFT.**
A model gain requires complete paired execution evaluation.

| Protocol | Use |
|---|---|
| smoke | Infrastructure/debug within dev; no solve-gain selection |
| dev/external_dev | Adaptive search and diagnosis |
| selection/external_selection | Limited aggregate candidate/checkpoint choice; adaptive |
| final_holdout/external_blind | One frozen campaign-end paired audit |
| none | Data, compatibility or training without solve score |

## Run index

Evaluator-only health work is registered below; no model inference or solver baseline has run yet. The initial installation probe
record is retained on the node under `.runtime/runtime-readiness/`; it does not
establish a model baseline. Add registered data, compatibility, search,
evaluation, trajectory or training runs here when they start. Routine documentation
maintenance does not create run folders. Unit checks are infrastructure evidence,
not a working harness or leaderboard result.

Before a run, copy the linked template, fill run.json, snapshot exact config/IDs and
add a planned index row. After it finishes, update the same row and link actual
results/failures. A prompt asset becomes a solver input only after explicit packaging
and an effective-loading check under the experiment contract.

## Frozen split

[cv_v1](_splits/cv_v1/README.md): dev75/selection27/final27/smoke13.
The unused original placeholders were removed and the real frozen split renamed
without changing any ID checksum. Only this version is operational.

External executable validation is not built. The final access log is append-only and
records public metadata exposure and authorized all129 evaluator-only environment
audits. No candidate/model has run; held-out detailed results stay closed. The local final is qualified; independent external_blind confirmation is required.
There are no final checks at phase transitions.
