# GitHub executable tasks → verified teacher trajectories

Phase C follows the freeze of strong A+B harness/prompts. Environment templates,
repo discovery and verifier design may begin earlier; mass teacher rollouts and
Gemma training require the gates. Validation: [cv_v1](validation.md).
Ready tool choices: [data-tools.md](data-tools.md).

## Relationship to organizer collection

The public schema exposes repo, exact base_commit, issue text, withheld patch and
test_patch, snapshots, graphs and embeddings. Reproduce this execution contract
and inference constraints. The organizer's private crawler and hidden repos are
not available; do not claim an exact reproduction of their internal collection.
Collect many Python repo/task families, including features and API changes.

## Pipeline checkpoints

| Step | Artifact | Reject/quarantine |
|---|---|---|
| Discover | GitHub API/GHArchive candidate index, exact IDs/URLs/timestamps | missing permissions/license, unavailable commit |
| Normalize | issue ↔ PR links, base/fix SHAs, source provenance | ambiguous merge parent, huge unrelated omnibus change |
| Split/dedup | repo/fork-family pools + duplicate component map | overlaps Kaggle selection/final, external eval or benchmarks |
| Snapshot | reproducible base checkout + archive SHA | submodule/LFS/generated assets unavailable |
| Build | Docker digest, Python/dependency pins, wheel cache, install log | nondeterministic/network-dependent task execution |
| Verify | clean base / base+test_patch / fix+test_patch JUnit and logs | no real failure, gold failure, flaky/empty/skipped required tests |
| Export | solver payload separately from evaluator labels | task text leaks fix solution or tests installed in solver view |
| Retrieve assets | base-snapshot symbol/async inventory, optional graph | asset built from fix/head or contains gold changed-file hints |
| Rollout | teacher/task/harness/prompt/seed provenance + observable actions | hidden test/gold leakage, unsupported action schema |
| Verify patch | competition-like production patch + withheld tests | agent-modified tests, only proxy score, invalid patch |

First pilot measures acceptance funnel, setup cost and problem-family coverage on
a small diverse repo pool; then choose corpus scale from accepted verified tasks/GPU-hour.
Execution requires Linux Docker workers; the Mac checkout is suitable for orchestration.
SWE-smith upstream does not support Mac/Windows execution environments.

## Collection details that affect truth

- Correct base before fix. Resolve squash/merge/rebase history; derive fix delta
  relative to chosen base. Never export current default branch as historical snapshot.
- Task text from issue/PR **before solution disclosure**. Timestamp/version source text;
  post-fix maintainer answers, patch explanation and generated changed-symbol summaries
  can leak the solution. Existing original `hints_text` not automatically safe.
  Use evidence that reproduces symptoms; synthetic issue construction marked synthetic.
- Separate production patch and test_patch by content and task-specific policy;
  tests in unusual paths, fixtures, snapshots, configs require review. A filename
  heuristic alone cannot reliably infer protected/scoring files.
- Gold patch may change build config. Historical-native environment may need that
  config, but competition resets protected files: classify `native_valid` versus
  `competition_compatible`. Distil primarily from the latter; do not teach inaccessible
  dependency changes as the solution. Dependency installation finishes before solver.
- Pin historical dependency/tool/Python versions; add tested competition-like Python
  compatibility flag rather than assuming every historical repo works on Python 3.13.
  Native-only tasks can be auxiliary data, not direct competition validation claims.
- Mine Python families beyond FastAPI/Rich/Requests: CLI/config, parsing/serialization,
  exceptions/validation, async/concurrency/HTTP, typing, data/rendering, API evolution.
  Record families and difficulty from execution evidence; balance by repo/components,
  not hardcoded percentages from a teacher's marketing score.
- Preserve task attribution/licenses, repository license at base, dataset license,
  teacher weights/API terms and commercial/prize eligibility. Organizers allow
  distillation conditionally; that does not override a model or API restriction.

## Verifier contract

Store predeclared required FAIL_TO_PASS and PASS_TO_PASS tests, execution commands,
JUnit/parser version, exit status, environment hashes and raw logs. Base+test_patch
must reveal the target behavior; fix+test_patch must pass F2P and predefined P2P.
Do not accept collection failure/missing-wheel as useful bug signal. Expected missing
new API and actual dependency ImportError need different diagnosis; ambiguous cases
are quarantined, not relabelled automatically as environment failures.
Require nonempty required test results, no unapproved skips, stable repeats for
flake-prone tasks. P2P subset chosen before teacher rollout, not after agent regression.

Solver starts from **base without withheld test_patch** and can read existing tests.
Gold and test_patch reside only in separate verifier process/mount. Post-rollout apply
only allowed production diff to fresh base, then install withheld tests and execute.
Never feed evaluator output/test names back into teacher/student task solving.
The user-authorized reference-guided offline teaching mode may supply the production
patch to GLM on development training tasks. Declare this privileged mode explicitly;
keep test_patch, expected labels and verifier outputs private. Student task prompts
contain only the original issue and base, with real re-executed observations. This
is supervised reconstruction, not blind teacher evaluation. Implementation and
export gates are owned by the [trajectory guide](../../src/gemma4_agent/trajectories/README.md).
Visible teacher tests/reproducers may differ from evaluator tests and are labelled.

Dedup units: repo/fork family, issue/PR chain, same base, patch/test hashes, normalized
problem similarity and changed-code near-duplicates. Exact hashes alone insufficient.
Exclude Kaggle selection/final task components (including related fixes in repo
history), external_selection/blind repos and benchmark eval tasks from trace/train.
For strict repo-disjoint experiments, exclude entire evaluation repo/fork families.
Keep benchmark-trained teachers' contamination caveat even after our own dedup.

## Accepted task record

```text
task_id, source_kind (real_pr|synthetic), repo, fork_family, issue_url, pr_url
base_commit, fix_commit, created_at, issue_snapshot_at, license_at_base
problem_statement, problem_provenance_hash, leakage_review
snapshot_sha256, environment_digest, python_version, install_lock_hash
production_patch_sha256, test_patch_sha256          [evaluator-only locations]
required_f2p, required_p2p, junit_parser_version    [evaluator-only locations]
base_result_hash, gold_result_hash, verifier_repeats, env_health
compatibility (native_valid|competition_compatible|quarantine)
split_id, pool, duplicate_component, task_family, difficulty_evidence
graph/index_builder_version, retrieval_asset_hashes
```

IDs/provenance in version control; large archives, tests, rollouts and secrets in
ignored/versioned storage with content hashes. No API tokens in logs or artifacts.

Native corpus export uses automated execution, environment and original-issue
provenance checks. Manual quality approval is not required; retain already identified
negative alignment/leakage decisions as exclusions. Export completed native subsets
while the full candidate queue continues, and distinguish subset readiness from
full-corpus completion. Native acceptance does not establish official harness
compatibility, benchmark isolation or permission to start teacher rollouts.

## Teacher bake-off and collection

GLM-5.3 is a verified available candidate; Qwen3.8-27B and Qwen3-Coder family serve
as cost/quality comparisons. Other names require exact model card/revision/license
confirmation, not a guessed Flash variant. No fixed teacher mixture before measurements.

On the **same accepted development tasks**, compare:

- A+B tools/prompts adapted to teacher tokenizer/chat template; record exact differences.
- Equal budget pass@1, verified successes/GPU-hour, retries, loop/error rate,
  patch quality, recovery examples and feasibility of fitting student context.
- Stronger/more diverse teacher on hard tasks only if incremental successes justify cost.
- Alternative richer OpenHands/mini teacher scaffold as separate ablation, followed by
  tool-contract projection/re-execution. Projection cannot invent omitted actions or observations.

Choose batch sizes/TP from measured VRAM+KV+interconnect. 8×H200 memory arithmetic
does not prove GLM throughput or concurrent capacity. API route requires provider
terms permitting intended distillation and competition use, and data privacy compatibility.
Collection records successful and failed attempts; selectively resample hard tasks
within budget. No mandatory 4–8 expensive rollouts per every easy task.

## Trajectory contract and recovery data

```text
trajectory_id, task_id, pool, teacher_id/revision, license/terms_record
harness_commit, prompt_hash, tool_schema_hash, environment_digest, seed
turns[{role, assistant_text/tool_call, args, actual_observation, elapsed_s,
       token_count, visible_context_hash, policy_version}]
final_patch_hash, verifier_result_hash, execution_label, termination_reason
repair_events[{mistake_turn, evidence, corrected_turns, recovery_verified}]
masking_policy, student_context_feasible, transformed_trace_provenance
```

Only actual observable actions/observations become action targets. Long teacher
reasoning is not automatically available, transferable or worth imitation. Tool names,
args and observation limits must match competition. Re-execute transformations that
change actions; shortening explanation alone still requires causal consistency review.

Success label from verifier. Near-success is diagnostic, not a positive reward.
Failure does not make every earlier action a negative: localization may be correct,
and timeout/environment can censor outcome. For DPO pairs require comparable task,
context and verifier; KTO task-level labels likewise need careful credit/noise handling.
Recovery data: resume from **student-produced** mistakes as well as teacher failures,
roll back isolated edits, repair using visible evidence, verify continuation. Privileged
gold hints used by a training sampler are explicitly marked and never enter inference.
No recovery training until stage D is authorized by passed gates.

## Tool adoption gate

Use [data-tools.md](data-tools.md) for component adoption and source-audit findings;
use the [pipeline guide](../../src/gemma4_agent/data_pipeline/README.md) for current
commands, measured acceptance and implementation limits. Compare ready builders
with pinned manual profiles on matched candidates in a registered dataset_build
experiment. Synthetic construction remains a separate branch.

Record accepted functional-task yield, setup/verification cost, leakage/flake rejects,
compatibility and diversity before scaling. Mass teacher collection follows the
research plan's A+B gate.
