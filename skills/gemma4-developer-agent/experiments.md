# Experiment contract — `experiment_v2`

One contract covers harnesses, prompts, compatibility, mining, trajectories and training.
Validation is defined by [validation.md](validation.md), **cv_v1**.
Create `experiments/YYYY-MM-DD_NNN_short-slug/` before execution; use UTC dates.
Copy [experiment-template.md](experiment-template.md) into experiment.md and fill its
registration first. Read [the run index](../../experiments/README.md) for parent evidence
and [the split manifest](../../experiments/_splits/cv_v1/manifest.json) for actual IDs/hashes.

```text
experiment.md             Hypothesis, registered budget/rule, outcome and limitations
run.json                  Immutable plan: versions, hashes, seeds and effective config
metrics.json              Actual aggregates; null until measured
per_task.jsonl            Task×seed observations for evaluation/teacher rollouts
config/                   Exact prompts, YAML, scripts, sampling and adapter config
splits/                   Actual ID copies and manifest hash
logs/                     Raw agent/tool/evaluator logs by task and seed
artifacts/                Patches, export hashes and data reports where applicable
```

Dataset builds use `per_item.jsonl` mining/verifier statuses. Training preserves loss,
throughput/checkpoint logs, data provenance and separate downstream evaluation links;
loss is not a solve score. Compatibility uses probe rows/logs and gate outcomes with
null resolve metrics. Empty folders are valid before execution, but done requires
the artifacts appropriate to the run type.

Routine document edits, cleanup and project integrity checks do not create experiment
folders. Update maintained files in place and run the relevant checks. Register actual
data builds, compatibility probes, prompt searches, model evaluations, trajectory
collection and training under this contract. Preserve their inputs/results; never
pretend a past run tested newer code or turn maintenance checks into solve-gain claims.

## run.json — register before execution

Example planned evaluation; replace every placeholder with actual values:

```json
{
  "schema_version": "experiment_v2",
  "exp_id": "2026-10-04_001_baseline-no-lora",
  "parent_exp": null,
  "phase": "A",
  "run_type": "evaluation",
  "hypothesis": "Establish stripped official baseline",
  "single_change": "baseline",
  "split_id": "cv_v1",
  "eval_protocol": "smoke",
  "dataset_sha256": "<actual hash>",
  "split_manifest_sha256": "<actual hash>",
  "task_ids_sha256": "<actual hash>",
  "health_manifest_sha256": "<actual hash>",
  "seeds": [0],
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
  "selection_rule": "smoke infra pass only; no solve improvement claim",
  "registered_at_utc": "<timestamp>"
}
```

`run_type`: `evaluation|compatibility|dataset_build|trace_collection|training|prompt_search`.
`phase`: A harness / B prompts / C tasks+trajectories / D training.
`eval_protocol`: `smoke|dev|selection|external_dev|external_selection|final_holdout|external_blind|nested_loro|none`.
`gold_all` is an evaluator-only `compatibility` exception for the user-authorized
all129 environment audit. It never evaluates a candidate/model or supplies holdout
feedback to tuning. Register access in final_access.jsonl; held-out detailed outputs
stay under `.runtime/closed-health`, and the published health mask contains dev75 only.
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
The baseline example retains the official prompt. A custom candidate such as
[root_v0.md](assets/prompts/root_v0.md) requires its own declared source/hash and
paired experiment; it is not a stripped official baseline.

Copy effective HTTP sampling and actual evaluator caps, not merely requested YAML.
Before execution starts, a registration correction may replace the planned revision
only if the original registration and superseded input bytes are retained with hashes,
the revision/reason/timestamps are explicit, and no outputs are reinterpreted as
preregistered. After execution starts, changed inputs require a new experiment.
Missing sampling propagation is a compatibility failure, not evidence for T=0 winning.
Data hash, health mask, IDs, seeds, tool schema and budget must match paired parent.
Bundled changes are valid system candidates; declare them and avoid causal claims
about individual components until component ablations.

## `per_task.jsonl`

Exactly one row per planned `instance_id × seed`. Repeats use distinct seeds or
explicit replicate IDs in a separate experiment, never overwrite a task row.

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
