# Harness, retrieval, recovery and prompt optimization

Validation: [cv_v2](validation.md). Runs: [experiment_v2](experiments.md).
Stages A+B do not train Gemma. Primary sources: [registry](reference.md).

## Compatibility before optimization

Follow the [plan's baseline gate](../../about_task/gpt_research/deep-research-report.md#a--establish-and-improve-the-harness)
before changing the submission. First reproduce complete upstream agents: original
control flow, tools, prompts, history processing, sampling and patch selection. Pin
the upstream source and dependencies. Declare necessary model, task-environment and
execution-transport substitutions before inference; do not label a prompt or tool
fragment port as the full agent. Historical native comparisons use the unchanged local task
verifier and frozen dev75; current deployable comparisons follow cv_v2. Installation and
environment differences are in the [runtime guide](../../runtime/README.md).

ADK packaging and L4 replay are later portability gates. A faithful native local
measurement need not already be a Kaggle submission. Implementations and their
declared differences are in [the harness component](../../src/gemma4_agent/harnesses/README.md).

Probe supported agent classes/tools/skills and actual sequential execution.
Generic ParallelAgent availability does not establish supported parallel inference.
Confirm effective eval_config: timeout_seconds is a command limit; max_tool_calls,
max_time_minutes and max_turns have separate semantics.

Trace YAML→ADK→LiteLLM→HTTP→vLLM for seed, temperature, top_p/top_k, thinking,
finish reasons and output limits. In some versions include_thoughts:false disables
actual thinking; verify it with a controlled test. Measure L4 context/KV with and
without LoRA, stdout/read limits and actual tool counting. submit_patch/get_status
may be exempt from tool-call count but still cost time/tokens.

Test new-file/diff submission and patch survival after exceptions, tool or context
overflow. Fallback extraction is not guaranteed. Verify package size, offline operation,
protected file restoration and required JUnit semantics before solve comparisons.

The full discussion refresh adds current evidence: the organizer reports seed/thinking,
reasoning-history, double-encoded outputs and dynamic LoRA KV settings fixed in the
latest wheelhouse. Treat these as reported fixes to probe on our pin, not permanent
defects. ADK 2.x features are unsupported; wheelhouse packages are authoritative.
Scripts inside skills are explicitly supported, while arbitrary callback/tool imports
remain constrained. Compaction, undeclared-tool patch loss and 12h overrun still need
exact-version survival checks. Primary evidence: [organizer fixes](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744794),
[supported ADK](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743800),
[scripts inside skills](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743573),
and the dated [full snapshot](../../about_task/discussions_snapshot/2026-10-04/manifest.json).

Use gemma4-swe-kit fake-model/replay tools as additional compatibility candidates.
Its local rendering and time proxy do not establish scored kernel/latency parity.
Test shell examples as run_command arguments versus prose bound to the declared tool;
track malformed tool-name errors and repair under shrinking budgets separately from
eventual solve. TFD's reproducer-first loop is an extra reproduction, without adopting
its reported scores. Keep raw forum/task analyses outside optimizer inputs.

## Corrected retrieval contract

Static audit: 127 graphs, 367985 nodes, 451198 unique call-edge triples, all reciprocal.
Indexed node sources have no AsyncFunctionDef roots; class source may contain async
methods. This is neither a complete nor a directed call graph. Missing nodes do not
prove missing functions. 127 embedding files exist; embedding quality/cosine collapse
has not been measured locally. Participant findings are hypotheses for our probes.

search_similar_code looks up an embedding for an already indexed symbol; it does not
encode arbitrary issue text. README matching variants and the reported exact-ID
contract in version 0.2.7 differ. Probe the pinned version and start with exact symbol IDs.

```text
issue entities / traceback / API names
 → rg exact names, strings, exceptions and tests; git grep/Python fallback if needed
 → relevant source/test slices and implementation conventions
 → optional search_similar_code(exact indexed symbol ID)
 → deduplicate paths/symbols; optional bounded graph expansion
 → narrow reproducer to test the causal hypothesis
```

Async/dynamic/self-method code and missing assets always retain lexical/source fallback.
After an empty symbol lookup, check the ID once and return to lexical navigation.
Repeatedly paraphrasing a natural-language query cannot repair this contract.
The old fixed weighted semantic fusion is removed.

Ablate lexical-only, +symbol neighbors, +graph, +test adjacency; then optional
async-aware AST inventories and BM25/TF-IDF through supported skills/scripts.
A custom neural query encoder needs a separate size/runtime/compatibility gate.
Build all assets from the base snapshot, never the fix/head; no gold file priors.

Dev-only diagnostics: gold-file recall@k, responsible-code latency, useful tokens,
empty lookup rate and async coverage. They supplement execution score and cannot
supply selection/final-derived learned skills or inference localization hints.

## Reproduce, improve, ablate

| Ready mechanism | Faithful baseline | Proposed improvement to test separately |
|---|---|---|
| mini-SWE thin loop | Native agent/model/parser/Docker tools and benchmark configuration | Bounded state summary and cheap targeted verification |
| Agentless stages | Full upstream localization, multi-patch repair, generated reproduction tests, visible regression tests and reranking | Evidence-driven stage transitions |
| SWE-agent ACI | Native SWE-ReX shell, complete tool bundles, prompts, history and review/submit | Concise actionable errors and repeated-action detection |
| RepoGraph/Repoformer | Selective structured retrieval | Lexical-first async fallback and bounded neighbors |
| live-SWE | Entire upstream configuration on a compatible pinned native mini backend | Port validated adaptation to supported ADK skills/scripts |
| OpenHands/Qwen Code/OpenCode | Native runtime, tools, original prompts and context policy | Port the validated action contract to the competition runtime |
| Conditional analyzer | Trigger on ambiguity/cross-file evidence | Compact report; measure solve per extra second |
| Bounded critic/retry | Sequential same-Gemma review/repair | Equal cap, no oracle hidden-test candidate selection |

Every relevant method receives a source/version, compatibility disposition, hypothesis,
reproduction run, improvement run and keep/reject/blocked/pending evidence.
New methods enter on transferability and expected solve/time value. Rejects remain
in the registry. First measure complete native recipes and their resource use.
Recipes with different patch counts or limits are full-system comparisons; they
cannot establish an equal-budget component gain. Then match budgets for Pareto
analysis and component ablations. Preserve the 32k context limit and record the
12-hour batch budget separately from upstream step and command limits. Do not
invent a per-task competition deadline from the 120-task total.

An analyzer is a candidate, not a mandatory default. A read/graph-only analyzer cannot
run rg; unrestricted run_command is not technically read-only because of a prompt.
Use enforceable permitted scripts or state the missing permission boundary explicitly.
Every scored role uses Gemma. Parallel inference requires exact-kit evidence.

## Recovery is a P0 research direction

Tool-loop reports, long-horizon mistakes, tight budgets and recovery literature make
this worth early investigation. Native mini/live comparisons have measured context
and format exits; their diagnoses belong in the [experiments](../../experiments/README.md).
Recovery variants are under evaluation; their solve contribution remains unproven.

| Failure | Recovery candidate | Measure |
|---|---|---|
| Repeated command/edit | Command+tree+observation fingerprints; repeat only with new evidence | Loops, wasted seconds, eventual resolution |
| Failed targeted test | Distinguish assertion from environment/collection failure; revise hypothesis | Opportunities and verified recoveries |
| Wrong turn | Preserve candidate diff and undo only the agent's failed edits | Regression rate, recovered solves and rollback cost |
| Context/output overflow | Bounded slices and compact state summary | Overflow, lost evidence and solve/time |
| Budget exhaustion | Early diff review and checkpoint outside production tree | patch_survived, no_patch and deadline hits |
| Invalid tool/empty graph | One concise lexical/test fallback | Repeated invalid calls and useful next action |

Verify when the pinned harness terminates after submit_patch; do not treat it as
a reusable checkpoint. A saved /tmp diff does not guarantee evaluator recovery: test survival. Unsupported callbacks cannot enforce
early-stop/retry hooks. Compare prompt compliance with enforceable skill scripts.
Later stage D uses student-mistake continuations, verified rollback/repair and PivotOPD.

## Prompt/skill matrix

1. Official, mini, Agentless and SWE-agent policies under one tool contract; pin prompts
   and preserve attribution.
2. Root components: triage/localization, tests, minimal edit, recovery and finish.
   Compare short and structured versions rather than prescribing a universal length.
3. Tool/schema examples, truncation, deadlines and checkpoint cues; unsupported tool
   names fail compatibility.
4. Analyzer reports and skill compression; count added turns/tokens and resolution.
5. GEPA reflective Pareto search and MIPROv2 instruction/demo search. gskill learns
   skills using SWE-smith+GEPA; train it only on development repo families.
6. CASD-style corpus-scale reflection: analyze static dev traces, derive compact rules,
   then evaluate the frozen candidate. Its published benchmarks are not SWE/Gemma;
   compare it against GEPA with matched data and total cost.
7. Measured sampling/thinking variants and reproducible seeds. Count optimizer,
   reflection, rollout and reasoning costs, not only finalist inference.

Optimizers/reflection teachers see dev/external_dev only. Log every candidate, ancestry,
budget and score, including failed search. No selection/final labels in demonstrations.
Optimize required execution under caps and explicit solve/time constraints/Pareto frontier,
not patch similarity or judge preference. Shortlist on dev, use limited paired selection
and external_selection, then freeze A+B. Joint harness/prompt search follows isolated
reproductions and interaction ablations.

Initial candidate: [root_v0.md](assets/prompts/root_v0.md); it has not been evaluated.
A prompt changed after SFT becomes a new registered paired experiment.

## Connect a candidate to the scored runtime

For each registered candidate, copy its selected prompt to the run's config snapshot
and the submission's prompts/system.md, or another explicit YAML include target.
The official local sample uses `instruction: !include prompts/system.md` in agent.yaml.
Keep that include and the allowed model/tool declarations valid under the pinned
compiler. Package selected runtime skills/scripts explicitly; the research skill
directory and repository AGENTS.md are not automatically solver instructions.

Record the included file hashes and the compiled/effective instruction in the
compatibility result. Inspect model-request traces to verify the expected prompt and
tool schema were actually loaded. File existence, copied YAML or a research-context
list alone does not prove runtime use. Preserve the solver/evaluator separation.
