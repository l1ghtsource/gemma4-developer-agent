# Canonical validation — `cv_v2`

Active from 2026-10-08 at the user's request. New comparisons use the exact external317
validation already prepared by a_akifev: ext/tasks_hidden_like.jsonl, cleaned snapshots,
per-task dependency locks and the pinned swegemma_eval.py/isolate.sh backend. We do not
reselect tasks, change the scorer or independently rebuild this validation.
The immutable [cv_v2 manifest](../../experiments/_splits/cv_v2/manifest.json) records
317 IDs, 194 repositories, source bytes and environment bindings.

All 317 tasks are external_dev: full development feedback is permitted. This is an
adaptive validation set, not a blind final or proof of private-repository transfer.
Inherited selection used gold-resolved/empty-patch-unresolved screening, at most three
tasks per repository and limited async coverage. Strict independent JUnit health is
unverified; primary scores include all 317 and healthy-only scores remain null.
Gold patches, verification tests and evaluator results remain outside solver packages
and sandboxes. A failed environment cannot be removed from the fixed denominator.

New solvers must be deployable Kaggle directories: agent.yaml, prompts, supported ADK
subagents/workflows and deterministic Python scripts in skills. Evaluate that exact
package through compile_submission. Native agents are source references; declare
unrepresentable loops, schedulers, sampling/reranking or context behavior. A wrapper
outside the submission cannot supply additional solver behavior.

The research scheduler uses independent per-task processes/sandboxes, a shared fair
queue and four vLLM servers on authorized GPUs 4–7. Concurrency must be verified with actual full-context task throughput and in-flight
requests; a short decode profile alone is insufficient. The active comparison uses
12 workers per GPU, matching Andrey's pool. Direct asynchronous transport closes
cancelled upstream calls; one connection per worker and no SDK HTTP retries prevent
invisible HTTP attempts. The official ADK retry plugin is retained. Research
batching does not establish competition throughput on four L4.
Context is 32768 including prompt, thinking and output. On 2026-10-08 the user
replaced unbounded task budgets with Andrey's sub1 settings for all eight methods:
4.5 minutes of virtual L4 session time, 45 counted tool calls, 80 model turns and a
300-second command timeout. These are chosen experiment budgets, not organizer
per-task requirements. Baseline uses the exact pinned sub1 package; the other seven
are declared Kaggle ADK ports. Register this changed protocol as new experiments;
preserve stopped unbounded runs as incomplete.

The virtual timer raises a non-retryable session timeout before yielding a model
response whose fitted cost exceeds the session budget. Match Andrey's three-times
H200 session hang guard, so ordinary H200 batching delay does not consume the L4
budget. The full fitted cost of an overshooting response is retained in timing
records; conservatism here is only within that fitted latency model. Missing usage prevents timing
qualification. Finite tool/turn limits use the pinned SDK's normal behavior. The
historical null-turn overlay only changes null budgets and preserves finite limits.

Record inherited command/output/continuation defaults actually applied. The private
Kaggle eval-config loader is not shipped; its handling of null budgets requires a
deployment check before claiming hidden-entrypoint parity.

Virtual L4 model time follows Andrey's sequential TP4 fit: 0.0289×output_tokens +
0.00069×new_prompt_tokens + 0.000055×prompt_tokens. Output includes thinking. New prompt
is growth since the previous call, or the whole prompt when its size decreases after
compaction. Replace measured model time; retain real setup, commands and tests.
Keep actual H200 and virtual time separate, and mark missing usage unqualified.
Compare projected stage1 cost for 120 tasks against 43200 seconds. Also report a fixed
source-order prefix under the proportional 317-task budget, with uncompleted suffix
included in the denominator. This estimate is not real L4 runtime/memory certification.
The active 270-second session allocation is explicitly user-selected; it is not derived as a competition rule.

On 2026-10-09 the user requested error-focused development probes before the next
full comparison and a safer deployment allocation after the
[exp045 deployment timing report](../../experiments/2026-10-08_045_opencode-kaggle-cv2/experiment.md#deployment-timing-follow-up).
The next study compares unchanged-policy controls
and improved descendants under a declared conservative profile: 240 virtual L4
seconds, 40 counted tools, 60 turns and a 60-second command cap. Guarded skill commands
use a 30-second inner cap. These budgets are research choices; prior frozen inputs
and results retain their original 270-second profile.

On 2026-10-10 the user raised the next research session allocation to 360 seconds.
New alpha comparisons use 40 counted tools, 60 turns and a 60-second command cap;
only the session allocation and matching wording change in their reference controls.
Existing 240-second studies remain frozen. The six-minute allocation is not a
competition rule and does not by itself fit 120 tasks into 12 hours. Retain full
overshooting-call cost and require measured mean/setup/startup plus reserve under
the same aggregate acceptance rule. Prompt early-finish guidance is not enforced.

New comparisons pace the stock skill executor's setup-inclusive task clock with
the same model-latency substitution as the agent timer. Its real setup/command cost,
original clock origin and command cap remain intact. Earlier studies used the
stock H200 wall clock for skill execution, which can refuse commands before the
fitted L4 budget during batched serving. Preserve those outcomes and record this
measurement limitation; they cannot isolate skill-policy quality. Register the
common clock correction for controls and descendants in new runs. Solver packages
and the installed SDK remain unchanged by this research-only clock overlay.

An explicitly registered official SDK update is a separate common protocol change.
Freeze its package bytes, versions and compatibility evidence for both controls and
descendants; retain the exact external317 data, IDs, locks and backend script.
swegemma 0.2.11 also filters protected test/config sections from submitted patches
and restores protected files before verification. Keep these official semantics
intact and record them; do not retrofit the filter onto old results, exclude their
failures or claim an isolated prompt gain across SDK epochs. Technical mock fixtures
bypass this filter, so also probe its behavior on a non-mock patch. SDK import-overlay
operation belongs in the [runtime guide](../../runtime/README.md).

Small regression cohorts are adaptively selected external_dev tasks, with explicit
failure-class reasons and successful-case controls. Register them as prompt_search
comparisons with their actual IDs and denominator; they are debugging evidence,
not a complete external317 validation score or an independent holdout. Every
subsequent full comparison still uses the unchanged 317 IDs in source order.
Reject fixes that lose prior successful behavior or merely hide errors. Preserve
failed candidates and promote only after a complete matched comparison.

On 2026-10-10 the user also authorized half-set comparisons to accelerate search.
Use the fixed [search_half_v1 cohort](../../experiments/_splits/cv_v2/search_half_v1/manifest.json):
159 of the unchanged 317 external_dev IDs, ranked by SHA-256 of the recorded seed
and task identity, then executed in source order. Selection uses no result labels;
the seed and IDs are frozen once and are not reselected for a candidate. All arms
and contemporaneous controls receive these same 159 IDs. Register these runs as
prompt_search and report the actual 159-task denominator, matched gains/losses,
retention and complete cost. This supersedes the full317-only search requirement
for future campaigns; the existing exp331–338 full317 series remains unchanged.
Promising unchanged packages still require complete matched external317 confirmation
and repeats of unstable gains before deployment selection. Neither the half-set nor
its remaining tasks become a blind holdout; all317 are development-exposed.

For deployment selection, require complete usage, explicit startup/setup/tool cost
and at least two hours of the 12-hour total reserved beyond the fitted 120-task cost.
The reserve is a development acceptance rule, not a guarantee of real L4 compliance.
Collect actual deployment timing before treating the proxy as calibrated; an H200
fit that contradicts a real Kaggle overrun must not qualify the submission by itself.

Old cv_v1 experiments are historical references and must not be ranked directly against
cv_v2 scores. Preserve all frozen cv_v1 files and exposure logs. Its selection/final
feedback restrictions remain in force; this migration does not reopen those tasks.

## Historical cv_v1 protocol and protected feedback

Reviewed 2026-10-06. This protocol describes the protected historical pools.
The unused original LORO placeholders were removed; the actual frozen
split was renamed without resampling, changing IDs or resetting exposure history.
The objective is to separate adaptive development/selection from final assessment
and evaluate transfer: [private tasks use other repositories](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744951).

## Actual data and assignment

`data/tasks.jsonl` contains 129 tasks: FastAPI67, Rich48, Requests13, HTTPX1.
The dataset hash is recorded in the [manifest](../../experiments/_splits/cv_v1/manifest.json).
Gold patches/tests are evaluator-only. They must never reach the solver or
selection/final prompt/training pipeline. ID files alone do not enforce isolation:
the evaluator must construct sanitized task payloads and never mount labelled
`tasks.jsonl` inside an agent sandbox.

Assignment uses only `instance_id`, `repo`, `base_commit`, `created_at`.
Group by repo+base_commit; two same-base pairs remain intact. Sort groups within
each repo by maximum task creation date, with commit tie-break. Assign latest whole
groups until ceil(20%×repo task count) to final, then the next quota to selection;
remaining groups go to dev. Actual counts take precedence over nominal 60/20/20.
This is temporal by task date; it does not prove absence of teacher pretraining
contamination. Newly discovered PR chains/forks/near-duplicates require a new
version before evaluation, never silent changes to frozen IDs.

| Pool | FastAPI | Rich | Requests | HTTPX | Total |
|---|---:|---:|---:|---:|---:|
| dev | 39 | 28 | 7 | 1 | 75 |
| selection | 14 | 10 | 3 | 0 | 27 |
| final_holdout | 14 | 10 | 3 | 0 | 27 |
| smoke, within dev | 4 | 4 | 4 | 1 | 13 |

Smoke uses seed42 and up to four dev tasks/repo. HTTPX is diagnostic-only and
excluded from the principal dev repo-macro score. Requests has only three tasks
in each selection/final pool; repository estimates have substantial uncertainty.

```bash
make split-check
make test
```

The generator refuses modified IDs/manifests or a changed dataset. New data requires
a new split ID and a registered migration; renaming never restores blindness.

## Access and feedback

| Pool/protocol | Purpose | Permitted feedback |
|---|---|---|
| smoke | Infrastructure, health, tools and packaging | Full dev traces; solve score cannot select a winner |
| dev | Harness/prompt search, diagnosis and later training | Offline labels/traces; gold excluded from solving |
| selection | Limited registered candidate/checkpoint choice | Aggregate solve/time/error metrics; no task-level solutions for tuning |
| external_dev | Search/debug on diverse executable repos | Full development traces |
| external_selection | Transfer and candidate/checkpoint choice | Aggregates; repositories/forks excluded from search/train |
| final_holdout + external_blind | One audit after configuration freeze | Closed evaluator first; feedback after the registered batch |
| gold_all, compatibility only | User-authorized CPU environment audit of all129 public tasks | Aggregate environment health; held-out raw results remain closed |

Repeated aggregate selection feedback is adaptive even when traces are withheld.
Preregister search budget, shortlist, metrics and decision rule; record every query.
If selection traces inform improvements, mark the pool development-exposed and
record the protocol violation. Do not manufacture a blind pool from remaining hard tasks.

## Final evaluation

Current information-isolation status: **qualified due to public metadata and environment audits**.
During the competition discussion review, a public title/task identity and organizer
statement exposed task-information metadata for fastapi_15661, a final ID. No gold
patch, actual hidden filename, withheld test labels or model result was inspected
during that discussion review. This incidental exposure is recorded in final_access.jsonl and the manifest. No
task-specific policy was created. Keep all 27 IDs and the denominator; do not remove
the affected task or resample a more favorable final. Report this as a qualified local
final audit, not a completely information-blind result. An independent external_blind
repo-family/component-disjoint audit is required for final confirmation.

Final stays closed during harness/prompt search, trajectory collection and every
SFT/RL checkpoint sweep. A+B/C/D transitions use selection/external_selection and
compatibility/runtime gates. They never consume final candidate feedback.
The user separately authorized evaluator-only gold/base environment checks on all
129 public tasks, including selection/final. Register every such access before execution.
Keep their raw patches, hidden-test output and per-task outcomes under
`.runtime/closed-health/<run_id>/`, outside published development artifacts and
optimizer/training inputs. Publish aggregate environment counts and the dev75 mask.
This exception is not a final model audit. Environment debugging is adaptive feedback,
so local-final blindness remains qualified and independent external_blind is mandatory.

After all candidates freeze, register baseline, a small finalist shortlist, identical
seeds/budgets and decision rule. Run one paired final batch on the same tasks/seeds.
This is one audit, not several independent tests. Any tuning after its feedback
makes final development-exposed; repeating it cannot establish a new unbiased gain.
A prompt-only Kaggle package may be prepared earlier using selection/runtime gates.
Public LB is a limited adaptive signal, not a reliable private medal cutoff estimate.

Access log: `experiments/_splits/cv_v1/final_access.jsonl`, append-only; it now contains
the public-source metadata record and evaluator-only all129 environment accesses;
no model has run. Register
`timestamp_utc, exp_id` (or diagnostic `run_id`), `purpose, candidate_hashes, revealed_fields, tuning_after_access,
final_still_blind` before evaluator access. An empty log means no registered access;
it is not proof of technical isolation or unknown historical non-exposure. Source
downloads are not themselves solver feedback, but public task analyses must never
enter a prompt optimizer, learned skill or training example for held-out tasks.
Use an explicit development-artifact whitelist; do not give optimizers the complete
about_task source archive or project checkout.
If prior users/agents inspected final labels for tuning, record that exposure and
do not claim a blind result. The all129 audit does not authorize solver access to labels.

## Mandatory external repository gate

Status: **not built**. Local cv_v1 exists; external task counts must not be invented.
Split repo/fork/related-owner families and duplicate components into development/train,
external_selection and external_blind before mining or teacher rollouts.
Exclude validation families from teacher tasks, student rollouts, prompt examples,
learned skills and RL curriculum. Preserve repository manifest, IDs, dates, licenses,
Docker hashes and verifier health.

Start with varied Python families: CLI, parsers, validation, async/HTTP, rendering/data,
typing and API evolution. Expand according to measured variance and failure coverage.
SWE-bench Verified/Lite are useful diagnostic controls; public models/traces may
have seen them, so they cannot be assumed uncontaminated blind validation.

## Why ordinary repeated LORO is not the main loop

A shared prompt tuned using all four repositories is not unseen-repo validation.
Repeatedly reading an outer repo's failures and rerunning the same folds consumes
test feedback. A genuine `nested_loro` study must independently repeat the entire
search/training pipeline for each outer repo without its tasks, patch-derived skills,
teachers or feedback, then evaluate it once. A singleton HTTPX fold has inadequate
statistical support. Main development uses dev/selection plus external repo pools.

## Health, metrics and uncertainty

Evaluator-only health checks require functional base+test_patch FAIL and
gold+test_patch PASS, nonempty required JUnit, no setup/collection errors and no
unapproved skip counted as PASS. Freeze the health mask before paired runs.
Final health checks are evaluator-only operations; the authorized all129 environment
audit supplies aggregates, qualifies local blindness and never supplies solver labels.

The supplied public dependencies are not automatically a healthy environment.
Use the evaluator-only [gold runner](../../scripts/validation/gold_health.py) under `gold_all`
and retain stock failures. Local dependency supplements and historical base-metadata
wheel profiles are documented in the [runtime guide](../../runtime/README.md); these are explicit local
environment changes, not proof of Kaggle parity. Do not repair tests, regenerate
snapshots, accept skipped required nodes or change the official scorer to obtain 100%.
Keep incompatible public cases in the primary denominator and report measured
gold health alongside model scores. Gold-patch failure alone does not prove that
every alternative patch must fail; distinguish demonstrated metric contradictions
from version, dependency, network and historical-fixture problems.

`env_healthy` is the frozen strict functional mask. Exclusion can mean gold failure,
base already PASS, or insufficient functional base evidence; it does not imply that
every subsequent candidate execution has an environment error. Actual scorer PASS
remains PASS, including outside the mask. Healthy-only restricts solved and planned
counts to the same frozen set. New candidate failures cannot change that set.

Environment health is not information sufficiency: some public task requests can
omit requirements inferred only from withheld tests. The organizer reports stronger
hidden-task review than public training-task review. Record predeclared development
clarity/ambiguity audits separately; do not relabel model failures as environment
errors or remove difficult tasks retrospectively. A secondary reviewed-task diagnostic
requires a frozen, candidate-independent rubric/mask and remains secondary. Independent
external validation must audit functional failures and observable task sufficiency.

Primary `resolve_rate_all = solved / planned(task×seed)` includes environment failures.
Healthy-only is diagnostic on the identical frozen mask; report actual env errors.
Never remove timeouts/agent errors or change the denominator to favor a candidate.
Incomplete runs are aborted/inconclusive; do not promote their partial score.

Report micro, per-repo and macro (HTTPX separately on dev), raw solved delta,
failure categories, setup+agent sum and agent mean/p95/max, no_patch, loops and overflow.
`n_eval` counts observations; `n_tasks` counts task IDs. Seeds do not create new tasks.
Finalists require ≥2 seeds, a third if unstable. Compare paired task×seed results;
bootstrap repo+base_commit clusters with seeds inside the cluster (prefer repo-stratified
resampling). Show confidence intervals and one-seed exact McNemar where appropriate.
With only three major repos, this is within-repo uncertainty, not unseen-repo inference.
Mean pass@1 is not any-seed oracle pass@k. +1/27 ≈3.7 percentage points is not alone
strong evidence of improvement. The descriptive script does not implement paired CIs.

## Runtime gate

Measure sequential competition-like L4 replay. Stage1 estimate =
startup + sum(setup+agent) + orchestration overhead + explicit reserve.
Patch-validation time is excluded. Stress slow tails, adapter context/KV capacity,
command limits and patch survival under overflow/errors. Six minutes average across
120 tasks already consumes 12h before startup/reserve; median/p90 alone is insufficient.
`get_status` does not guarantee global remaining time or budget transfer across tasks.
Soft early exit is allowed only within a tested hard per-task cap.
