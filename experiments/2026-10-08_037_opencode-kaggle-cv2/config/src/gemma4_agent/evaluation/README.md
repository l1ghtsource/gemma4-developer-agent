# Packaged Kaggle evaluation

The active pool evaluates seven declared ADK ports on exact external317. The user
requested Andrey's existing validation: no new filtering or environment selection.
Validation access and inherited limitations belong in the [validation contract](../../../skills/gemma4-developer-agent/validation.md).

```bash
PYTHONPATH=src .venv-eval/bin/python -m scripts.harnesses.kaggle_pool launch --workers-per-gpu 8 --base-port 8440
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
Four TP1 H200 servers on physical GPUs 4–7 allow vLLM to batch overlapping requests;
32 independent workers have separate processes, sandboxes and evaluator artifacts.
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
native tools are mapped to official workspace tools. Effective prompts and tool schemas
are captured in each worker's http_requests.jsonl outside the solver sandbox.

The pool pins/imports Andrey's swegemma_eval.py and isolate.sh. Gold patches and hidden
verification inputs remain evaluator-only under artifacts; sandbox commands cannot
read their host paths. Source-order task IDs are frozen and never selected from model
outcomes. Full metrics require all 317 observations. Infrastructure process failures
abort the campaign with incomplete metrics; they cannot silently disappear.
The original backend bytes remain frozen. The execution overlay opens existing shared
CPU-slot files for reading before flock, allowing both users to share the same core
locks without changing their permissions. Sandbox installs use a private copy-on-write
clone of Andrey's available cached archives with his uv 0.8.16; colleague files are not
modified. This host adaptation is recorded separately from the validation inputs.

L4Clock replaces measured model latency with Andrey's sequential TP4 token fit and
retains real setup/tool time. H200 wall time remains separate. Complete primary solve
rate and projected 120-task cost are reported alongside a fixed-order proportional
budget-prefix score on denominator 317. This prefix is a timing diagnostic, not a
new filtered set or a real L4 benchmark. No additional per-task budget is imposed.
The package explicitly declares null task/tool/turn budgets, and the SDK worker applies
them with EvaluationBudget. Swegemma 0.2.7 nevertheless has a hardcoded 500-call
fallback for null turns. A hash-pinned, in-memory budget overlay replaces that
fallback with infinity and uses the documented ADK RunConfig(max_llm_calls=0).
Explicit finite budgets retain their stock behavior. Installed SDK files, solver
logic, scorer and validation backend are unchanged; overlay hashes are registered.
This is a local runtime override, not a deployable solver feature. The private Kaggle eval-config loader is not shipped;
its treatment of null values remains a deployment check. Official command timeouts,
output caps and continuation behavior are retained and recorded.
Missing provider usage prevents runtime qualification. Four-L4 memory/KV capacity and
real latency require a separate deployment measurement.
