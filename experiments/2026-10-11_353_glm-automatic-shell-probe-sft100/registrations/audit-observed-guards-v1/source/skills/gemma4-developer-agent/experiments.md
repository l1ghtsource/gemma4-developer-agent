# Experiment contract — `experiment_v2`

An experiment tests a concrete idea and measures its result: a model baseline,
harness or prompt comparison, training objective, teacher strategy, or data-method
comparison. State the hypothesis, intentional change, evaluation budget and decision
rule before execution. Validation follows [cv_v2](validation.md); historical cv_v1 runs retain their original protocol.

Installation, dependency resolution, smoke/debug checks, package compilation,
model downloads and gold-patch environment audits are technical work. Keep any
needed logs and input hashes in ignored `.runtime/diagnostics/<kind>/<run_id>/`.
They do not create experiment folders, use `experiment_v2`, or enter the run index.
Ordinary data downloads/conversions also do not become experiments unless they test
a declared data method. Routine edits update maintained files in place.

Create `experiments/YYYY-MM-DD_NNN_short-slug/` before a research comparison; use UTC.
Copy [experiment-template.md](experiment-template.md), fill the registration, and add
an entry to [the run index](../../experiments/README.md). Preserve failed comparisons
as well as successful ones.

```text
experiment.md             Hypothesis, budget, decision rule, result and limitations
run.json                  Immutable plan: versions, hashes, seeds and effective config
metrics.json              Actual aggregates; null until measured
per_task.jsonl            Task × seed observations
config/                   Exact prompts, YAML, scripts, sampling and adapter config
splits/                   Actual IDs and manifest hash
logs/                     Agent/tool/evaluator or training logs
artifacts/                Patches, exports and data-method reports
```

Data-method experiments use `per_item.jsonl` for curation/verifier outcomes.
Training preserves data lineage, loss and throughput logs, checkpoints and linked
execution evaluations. Loss is not a solve score. A completed comparison requires
the outputs appropriate to its declared run type.

## run.json — register before execution

Example planned evaluation; replace every placeholder with actual values:

```json
{
  "schema_version": "experiment_v2",
  "exp_id": "2026-10-06_001_official-sample",
  "parent_exp": null,
  "phase": "A",
  "run_type": "evaluation",
  "hypothesis": "Measure the unmodified official sample baseline",
  "single_change": "None; retain both sample adapters and all source files",
  "split_id": "cv_v1",
  "eval_protocol": "dev",
  "dataset_sha256": "<actual hash>",
  "split_manifest_sha256": "<actual hash>",
  "task_ids_sha256": "<actual hash>",
  "health_manifest_sha256": "<actual hash>",
  "seeds": [],
  "replicates": [0],
  "observation_key": "replicate_id",
  "effective_http_seed": null,
  "model": "gemma-4-31b-it-qat-w4a16-ct",
  "model_revision": "<actual revision>",
  "git_commit": "<actual commit>",
  "dirty_diff_sha256": "<hash or null>",
  "candidate_sha256": "<all config files hash>",
  "research_context": [
    {"path": "skills/gemma4-developer-agent/validation.md", "sha256": "<actual hash>",
     "purpose": "Validation/feedback contract read for this run"}
  ],
  "solver_artifacts": [
    {"source_path": "data/sample_submission/prompts/system.md",
     "snapshot_path": "config/prompts/system.md", "submission_path": "prompts/system.md",
     "yaml_reference": "agent.yaml instruction include", "sha256": "<actual hash>"}
  ],
  "harness": {
    "swegemma": "<version>", "adk_submission": "<version>",
    "adk_eval_core": "<version>", "google_adk": "<version>",
    "litellm": "<version>", "vllm": "<version>",
    "wheelhouse": "<version+hash>", "docker_digest": "<digest>"
  },
  "hardware": {"gpu": "<actual>", "gpu_count": null, "tp": null},
  "effective_config": {
    "max_model_len": null, "max_tool_calls": null, "max_turns": null,
    "max_time_minutes": null, "timeout_seconds": null,
    "temperature": null, "top_p": null, "top_k": null,
    "seed_verified_at_http": false, "thinking_mode_verified": false
  },
  "search_budget": null,
  "selection_rule": "Establish complete dev pass@1 and runtime under the declared budgets",
  "registered_at_utc": "<timestamp>"
}
```

`run_type`: `evaluation|dataset_build|trace_collection|training|prompt_search`.
Dataset and trajectory runs require a declared research comparison.
`phase`: A harness / B prompts / C tasks+trajectories / D training.
`eval_protocol`: `dev|selection|external_dev|external_selection|final_holdout|external_blind|nested_loro|none`.
`smoke` and `gold_all` are technical protocols stored in `.runtime/diagnostics/`,
not experiment protocols. Held-out gold-health access remains logged before execution
in final_access.jsonl; raw held-out details remain in `.runtime/closed-health`.
Only dev task-level health masks may be published. Selection/final masks and raw
evaluation outputs remain in closed storage; registered aggregate health diagnostics
use the pre-run mask without publishing task-level feedback.
Not all run types require serving fields: explicitly `null` / `not_applicable` with reason.
For prompt_search record optimizer version, reflection teacher/license, search seed,
candidate budget/number, evaluation-task budget and every candidate's ancestry/score.
Dev search results are development results, not a selection score.

`research_context` records the relevant documents actually consulted, with source
hashes and purpose; it is an audit declaration, not automatic context injection.
`solver_artifacts` maps selected deployment prompts/skills to exact snapshot and
submission paths/hashes. Use an empty list with a reason for runs without a solver.
Record effective loading in runtime traces/compatibility results; do not place
research documents, split metadata or evaluator labels in the solver package.
The active baseline is defined by the [research plan](../../about_task/gpt_research/deep-research-report.md#current-completion-status).
The official-sample schema above is an example, not a required candidate. A custom
candidate such as [root_v0.md](assets/prompts/root_v0.md) requires its own declared
source/hash and a paired experiment after the active baseline is complete.

Copy effective HTTP sampling and actual evaluator caps, not merely requested YAML.
Before execution starts, a registration correction may replace the planned revision
only if the original registration and superseded input bytes are retained with hashes,
the revision/reason/timestamps are explicit, and no outputs are reinterpreted as
preregistered. After execution starts, changed inputs require a new experiment.
Missing sampling propagation is a compatibility failure, not evidence for T=0 winning.
Data hash, health mask, IDs, seeds, tool schema and budget must match paired parent.
Bundled changes are valid system candidates; declare them and avoid causal claims
about individual components until component ablations.

An infrastructure-only controller repair may continue existing runs when the frozen
worker, solver, evaluator, sampling, budgets, task order and environment pins remain
unchanged. Keep every completed observation, including failures and timeouts. Only
attempts without an observation may be retried after an infrastructure interruption;
preserve their artifacts and logs before retrying. Record the controller revision,
previous abort state and retained observation hashes in technical diagnostics, with
continuation metadata in metrics.json. Missing interrupted usage prevents a complete
end-to-end research timing claim. Changed execution inputs still require new runs.

## `per_task.jsonl`

Exactly one row per planned `instance_id × seed`. Repeats use distinct seeds or
explicit replicate IDs in a separate experiment, never overwrite a task row.
The unchanged sample omits seed: use seed=null, an explicit replicate_id, seeds=[]
and replicates=[0]. Do not label this as HTTP seed 0 or a paired RNG experiment.

```json
{
  "instance_id": "<id>", "repo": "<owner/repo>", "seed": 0,
  "resolved": false, "outcome": "fail", "env_healthy": true,
  "agent_wall_s": 0.0, "setup_wall_s": 0.0, "n_tool_calls": 0,
  "input_tokens": null, "output_tokens": null, "max_context_tokens": null,
  "failure_bucket": "right_file_wrong_patch",
  "loop_events": 0, "recovery_opportunities": 0, "successful_recoveries": 0,
  "patch_survived": null,
  "log_path": "logs/<id>/seed-0.jsonl",
  "evaluator_result_path": "artifacts/<id>/seed-0/result.json"
}
```

Zeros above illustrate numeric types; actual rows contain measured values.
`outcome`: `pass|fail|no_patch|invalid_patch|timeout|env_error|agent_error`.
`env_healthy` comes from the **frozen pre-run health manifest**, not candidate outcome.
The mask describes the pre-run functional health audit, not the candidate's outcome.
An excluded task can have a real scorer PASS (for example, the base already passes).
Preserve that PASS in `resolve_rate_all`; do not rewrite it as `env_error`.
Healthy-only uses both the numerator and denominator restricted to the frozen mask.
Record `env_error` only for an observed environment failure during that execution.
If a prechecked healthy task has a new runtime environment failure, outcome is
env_error but env_healthy stays true; healthy denominator does not change post hoc.
`resolved=true` only for evaluator PASS. Hidden required tests never enter solver
payload or visible evaluation traces for selection/final. Store those labels in
evaluator-only artifacts; aggregate reports must not leak issue-level solutions.
Failure buckets: localization / patch / tool_loop / context_overflow / verification /
recovery / timeout / environment / submission / other (single primary + optional tags).

## `metrics.json`

Evaluation derived section is generated by `scripts/validation/summarize_eval.py`; do not edit
rates manually. Add lifecycle fields around that section in the final run record:

```json
{
  "schema_version": "experiment_v2", "exp_id": "<same as run.json>",
  "status": "planned", "incomplete": true,
  "started_at_utc": null, "finished_at_utc": null,
  "derived": null,
  "stage1_replay": {"startup_s": null, "overhead_s": null, "reserve_s": null, "total_s": null},
  "paired_comparison": null,
  "decision": "pending", "decision_reason": null
}
```

Lifecycle: planned → running → done / aborted / invalid.
Decisions: pending / baseline / keep / reject / inconclusive.
`done` + complete rows + matching protocol is required for a complete evaluation claim.
Primary derived fields: `n_tasks`, `n_eval`, `n_solved`, `resolve_rate_all`,
`resolve_rate_healthy`, `n_env_error`, outcome counts, repo/seed results,
mean/median/p90/p95/max agent time and sum setup+agent per seed.
With multiple seeds report mean solve rate, not any-seed solved oracle.

```bash
uv run --locked python -m scripts.validation.summarize_eval --per-task experiments/<exp_id>/per_task.jsonl \
  --ids experiments/<exp_id>/splits/eval_ids.txt --seeds 0 1 \
  --health-manifest experiments/<exp_id>/config/health_manifest.json \
  --diagnostic-repos encode/httpx --out experiments/<exp_id>/derived_metrics.json
```

Health manifest contains `tasks: {instance_id: {repo: "owner/repo", env_healthy: true}}`
plus environment/test/parser provenance hashes from the evaluator. Script rejects
missing/duplicate observations, invalid resolved/env states and changed health masks.
`derived_metrics.json` is a standalone generated intermediate; final `metrics.json`
includes it under `derived`. Script does not compute uncertainty or read evaluator
JUnit: actual evaluator and paired analysis still required. CI uses grouped task
units, seed replicas inside, as specified in validation.md.

Dataset runs report candidate/accepted/build_error/no_functional_fail/flaky/leakage
reject counts, repo/family/license coverage, setup time, provenance and manifest hashes.
Teacher runs additionally report verified success/hour, cost, repair/recovery coverage,
tool schema validity and student-context feasibility. Training runs report throughput,
memory, objective, masking/length checks, checkpoint/export parity and evaluation links.

Before execution: add a planned row to the run index. After execution: fill the
template's results/decision and update that row; retain rejects as well as winners.
No row may invent a
number before evaluation; use `—` / `null` and a clear status.

## Active external317 Kaggle comparisons

New comparisons use cv_v2 external_dev and a packaged config/submission, with an
identical artifacts/submission.zip. The package contains only declared agent configs,
prompts and allowed skill scripts. Preserve exact source pins and transfer limitations
in config/candidate_source.json; a native parent does not imply native equivalence.
Register complete 317-task unseeded replicates after technical compilation/tool gates.
Every task retains an observation and the planned denominator includes all failures.

The user-authorized 2026-10-09 regression studies use smaller adaptively selected
external_dev cohorts before full evaluation. Record run_type=prompt_search, the
cohort purpose, actual task IDs, parent-trace selection reasons, candidate count and
keep/reject rule before model execution. Do not call a regression-cohort percentage
the external317 validation score. Compatibility fixtures remain technical diagnostics.
Keep the compared package identical when it advances to complete external317.

The inherited Andrey environment screen is not a frozen strict healthy-only mask.
For this campaign env_healthy is null and resolve_rate_healthy remains null; report
all-task metrics and actual environment failures. The pool component generates its
metrics with fixed-denominator checks rather than passing unknown health as false to
the legacy cv_v1 summarizer. Actual H200 and virtual L4 time are separate. Budget
qualification uses the 12-hour/120-task projection and fixed-order proportional
external317 prefix; a complete functional solve score can exceed the runtime budget.
