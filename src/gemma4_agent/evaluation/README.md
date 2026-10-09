# Packaged Kaggle evaluation

The active pool evaluates seven declared ADK ports and the pinned Andrey sub1 baseline on exact external317. The user
requested Andrey's existing validation: no new filtering or environment selection.
Validation access and inherited limitations belong in the [validation contract](../../../skills/gemma4-developer-agent/validation.md).

```bash
PYTHONPATH=src .venv-eval/bin/python -m scripts.harnesses.kaggle_pool launch --workers-per-gpu 12 --budget-profile andrey --base-port 8440
```

The pool first builds and compiles packages and runs per-method technical probes on
a tiny synthetic repository through the same backend. This fixture is outside cv_v2;
its task, hidden test and reference patch never enter a solver package. Each package
must execute tools, provide complete usage and solve that fixture through the scorer.
For a technical retry, --reuse-probes accepts a previous diagnostic campaign. It
reuses passing evidence only when package, sampling, model, SDK, sandbox uv and
backend hashes match, verifies frozen inputs and records the source evidence hash.
Changed or failed packages must pass a fresh probe before research registration.
After those gates it registers immutable experiments and fills a shared fair queue.
Four TP1 H200 servers on physical GPUs 4–7 allow vLLM to batch overlapping requests.
Each worker has a separate process, sandbox and evaluator artifacts.
Authoritative source snapshots, package hashes, candidate limitations, exact IDs and
backend bytes are retained per run. The evaluated config/submission directory is also
exported at artifacts/submission.zip with agent.yaml at the archive root. No top-level
submissions directory is created.

The stock compiler and registered tools execute the solver. Python helper code is
inside skill scripts. Native SDK/CLI loops and unavailable APIs are explicitly
substituted by declarative structures; these results are Kaggle ports, not original
native benchmark reproductions. Agentless retains hierarchical stages and transferred
AST/patch utilities, including async indexing; its native 40-sample test/reranking
recipe is not reproduced. SWE-agent retains its editor behind skill dispatch. Other
native tools are mapped to official workspace tools. The baseline solver files are copied byte-for-byte from Andrey's submissions/sub1 and verified against the captured source hashes. Effective prompts and tool schemas
are captured in each worker's http_requests.jsonl outside the solver sandbox. HTTP
response choices, status, usage and latency are recorded separately, before ADK
processes the response. This does not expose the pre-parser model token stream.
A direct AsyncOpenAI
connection with httpx observation replaces the forwarding HTTP server; cancelling a
model call closes the actual upstream socket. Each worker has one connection and
SDK HTTP retries are disabled; the stock ADK retry plugin still handles transient
errors. Transport timeout exceeds the H200 session hang guard and does not add a
shorter task deadline. Sampling validation still examines the actual HTTP bytes.

The pool pins/imports Andrey's swegemma_eval.py and isolate.sh. Gold patches and hidden
verification inputs remain evaluator-only under artifacts; sandbox commands cannot
read their host paths. Source-order task IDs are frozen and never selected from model
outcomes. Full metrics require all 317 observations. Infrastructure process failures
abort the campaign with incomplete metrics; they cannot silently disappear.
During active jobs the controller probes each server's HTTP health route every ten
seconds, with a five-second response timeout. Three consecutive failures abort the
campaign and retain technical evidence. A responsive server imposes no new task
deadline. Serving parser changes are frozen separately as described in the
[runtime guide](../../../runtime/README.md#local-environment-differences); old stock
probes cannot qualify a patched server, and continuations retain the registered parser.
For an unchanged interrupted campaign, use the continuation rules in the experiment
contract. The controller verifies frozen input/runtime hashes, retains every completed
outcome and moves incomplete attempts to artifacts/.interrupted before retrying them.
It records the previous state and controller revision in .runtime/diagnostics.

```bash
PYTHONPATH=src .venv-eval/bin/python -m scripts.harnesses.kaggle_pool resume --campaign .runtime/diagnostics/kaggle-pool/<campaign>
```

Cleanup runs after the worker process tree stops. It restores owner access to
test-created restricted directories without following symlinks outside the sandbox.
An unrecoverable cleanup error retains the sandbox with a diagnostic record and does
not invalidate a completed observation or cancel the other workers. Retry model time
is reported separately from incomplete infrastructure attempts; the latter prevent
a complete end-to-end research clock claim. Recovery startups enter the conservative
projection, and original solver inputs remain unchanged.

Development failure inspection uses `python -m scripts.validation.analyze_failures <run>`.

`python -m scripts.validation.audit_traces <run> --output <diagnostic.json>` also
measures action categories, edit/verification errors, protected-file changes,
post-submission actions, compaction tokens and incomplete cost accounting. These
signals require causal trace inspection; they do not relabel original outcomes.
`python -m scripts.harnesses.development_study <study.json>` runs explicit candidate
lists on frozen development regression IDs or exact full external317. Regression
cohorts are separately registered prompt_search studies, with success controls and
selection reasons, and never supply the full validation score. Solver behavior is
entirely in the packaged YAML/prompts/skills. Budget ownership remains in the
validation contract.
Development probes also inspect actual HTTP context delivery. Every solving stage
must receive the fixture issue in its first request, every declared output_key must
deliver its final report to another stage, and a workspace-capable repair request
must occur. An independent submission stage must actually submit exactly once.
A recovered passing diff alone cannot qualify a package with a broken handoff.
The registered skill-executor pacing policy substitutes model latency inside the
SDK module's task clock while retaining its setup-inclusive origin and command
timeout. It does not modify the solver archive or installed SDK files. Legacy
source snapshots retain their stock H200 skill clock. Comparisons reject mixed
skill-clock policies; the common measurement change requires fresh probes and
matched controls as described in the validation contract.
`python -m scripts.validation.compare_study <pool.json> --output <report.json>`
requires completed, unchanged packages and exact matched task IDs. It reports
gains and losses against each method's control240; `--control <experiment_name>`
declares a common control for a full cross-method comparison. The repository-cluster
interval is descriptive on adaptive development tasks, with unpaired model RNG.
The report covers observed tools, localization-stage activity, edits, repeated actions,
compaction usage and verification conflicts. These are heuristic signals rather than
causal labels. Full request/trace bytes remain on the evaluation host. Explicitly
registered per-stage generation settings are audited at HTTP without modifying them.
ADK compaction omits its generation limits but inherits the compiled model route's
thinking settings. The audit validates that route against registered sampling;
it does not assume every candidate uses the baseline's 4096-token thinking budget.
When thinking is disabled and its declared budget is zero, the pinned SDK omits
thinking_token_budget. The observer accepts that omission only with the explicit
disabled thinking mode; positive budgets still require an exact HTTP value.

The original backend bytes remain frozen. The execution overlay opens existing shared
CPU-slot files for reading before flock, allowing both users to share the same core
locks without changing their permissions. Sandbox installs use a private copy-on-write
clone of Andrey's available cached archives with his uv 0.8.16; colleague files are not
modified. This host adaptation is recorded separately from the validation inputs.

L4Clock replaces measured model latency with Andrey's sequential TP4 token fit and
retains real setup/tool time. H200 wall time remains separate. Complete primary solve
rate and projected 120-task cost are reported alongside a fixed-order proportional
budget-prefix score on denominator 317. This prefix is a timing diagnostic, not a
new filtered set or a real L4 benchmark. Profile selection and budget ownership
belong in the validation contract; each run freezes the selected values.
The package declares the selected budgets in eval_config.yaml and the SDK worker applies
them with EvaluationBudget. The legacy unlimited profile declares null values. Swegemma 0.2.7 nevertheless has a hardcoded 500-call
fallback for null turns. A hash-pinned, in-memory budget overlay replaces that
fallback with infinity and uses the documented ADK RunConfig(max_llm_calls=0).
Explicit finite budgets retain their stock behavior. Installed SDK files, solver
logic, scorer and validation backend are unchanged; overlay hashes are registered.
This is a local runtime override, not a deployable solver feature. The private Kaggle eval-config loader is not shipped;
its treatment of null values remains a deployment check. Official command timeouts,
output caps and continuation behavior are retained and recorded.
Missing provider usage prevents runtime qualification. Four-L4 memory/KV capacity and
real latency require a separate deployment measurement.

To select concurrency, --profile-request accepts a saved external_dev HTTP request
trace. Before the probes it measures identical fixed 256-token decode work at 8, 12,
24 and 32 overlapping requests, rotates levels across GPUs and reports the smallest
batch within 5% of the best measured token throughput. It does not change the declared
research worker count. Technical sampling overrides
apply only to this profile; research sampling is unchanged. The shared prompt/cache
benchmark is not a solve score or a promise of the same task-speed gain. Profile inputs,
measurements and selection stay in .runtime/diagnostics. Check actual queue throughput,
KV pressure and model latency after launch. A decode profile alone must not select
production concurrency: a 32-worker real-task pilot exposed duplicate requests and
queue growth despite good short-decode throughput. The current campaign starts at
12 workers per GPU, matching Andrey's pool; subsequent increases require actual
request concurrency and task-speed measurements.

Virtual L4 session timeout is raised before an over-budget response can invoke tools.
It inherits EvalCoreError so the model retry plugin cannot retry it. Like Andrey, the
H200 wall-clock session guard is three times the virtual budget. Usage logs retain the
full fitted cost of the completed over-budget generation; the 120-task projection is
therefore conservative. The working diff is recovered through the stock runner.
