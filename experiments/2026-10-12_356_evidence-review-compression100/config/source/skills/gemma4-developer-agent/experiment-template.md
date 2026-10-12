# {{EXP_ID}} — {{TITLE}}

Canonical format: [experiments.md](../../skills/gemma4-developer-agent/experiments.md).
Validation: [validation.md](../../skills/gemma4-developer-agent/validation.md), `cv_v1`.

## Registered before run

| Field | Value |
|---|---|
| exp_id / UTC date / phase / run_type | |
| parent_exp / candidate_hash | |
| hypothesis | |
| intentional change; bundled component changes | |
| split_id / eval_protocol / manifest + ID hashes | |
| dataset + frozen health manifest hashes | |
| model revision / adapter / tool schema | |
| research_context paths/hashes and purpose | |
| solver_artifacts source/snapshot/submission paths and hashes | |
| exact wheels / Docker / hardware / effective sampling+budgets | |
| seeds / search budget / expected task × seed count | |
| paired selection rule / runtime reserve / stop conditions | |

`run.json` is the full snapshot. List artifacts in `config/` and `splits/`.

## Validity

- [ ] A concrete research hypothesis and intended change are stated; this is not a technical check.
- [ ] Appropriate protocol: dev is tuning, selection is adaptive choice; smoke/gold_all use `.runtime/`.
- [ ] Final candidate/model feedback stays closed until the final audit; authorized gold_all environment access is separately logged.
- [ ] Solver cannot access gold patch/test_patch/evaluator-only labels.
- [ ] Paired baseline/candidate use identical tasks, seeds, health mask and runtime.
- [ ] Versions and effective settings measured, changes documented.
- [ ] Selected prompts/skills are explicitly included and effective runtime loading checked.
- [ ] Research sources, split files and evaluator-only artifacts are excluded from solver context.
- [ ] Full planned observations available; aborted/invalid runs labelled.
- [ ] Env errors shown in all-task denominator and separately in healthy diagnostic.
- [ ] No independent-gain claim from reused selection feedback or public benchmark contamination.

## Results from artifacts

| Metric | Parent | Candidate | Paired delta / uncertainty |
|---|---:|---:|---|
| solved / n_tasks / n_eval | | | |
| resolve_rate_all (primary) | | | |
| resolve_rate_healthy / env errors | | | |
| per-repo / macro (HTTPX diagnostic) | | | |
| mean / p95 / max agent seconds | | | |
| sum setup+agent / stage1 replay / reserve | | | |
| no_patch / invalid / timeout / context overflow | | | |
| tool calls / loops / recovery success | | | |

For data-method and training runs replace evaluation table with the appropriate
metrics from experiments.md and link downstream evaluation exp_id. Never use loss
as evidence of solve-rate gain.

## Failure analysis and decision

Dev-only issue-level analysis; selection/final only authorized aggregate feedback.
`keep|reject|inconclusive|baseline`: reason, effect size and cost/runtime tradeoff.
Separate observed facts from hypotheses. Record all environment/comparison drift.

Links: `run.json`, `metrics.json`, `per_task.jsonl` / `per_item.jsonl`, `logs/`,
`config/`, `splits/`, `artifacts/`. Next experiment: one justified follow-up.
