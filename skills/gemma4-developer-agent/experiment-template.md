# Experiment: {{EXP_ID}} — {{TITLE}}


| Field             | Value                                                       |
| ----------------- | ----------------------------------------------------------- |
| **exp_id**        | `YYYY-MM-DD_NNN_short-slug`                                 |
| **date_utc**      |                                                             |
| **phase**         | A / B / C                                                   |
| **operator**      |                                                             |
| **status**        | planned | running | done | aborted | invalid                |
| **git_commit**    |                                                             |
| **hypothesis**    | One sentence: what should improve and why                   |
| **single_change** | Exactly one intentional delta vs parent exp (or `baseline`) |
| **parent_exp**    | `exp_id` or `none`                                          |
| **split_id**      | `cv_v1`                                                     |
| **eval_protocol** | `smoke` | `loro` | `final_holdout`                          |


## Honesty checklist (must all be true)

- [ ] `eval_protocol` matches the claim (smoke ≠ LORO ≠ final_holdout)
- [ ] Keep/reject for harness/prompts uses **LORO** (not smoke alone)
- [ ] Ship / post-train claims use **final_holdout** (not LORO alone as ship proof)
- [ ] Same harness / wheelhouse / model / seeds as parent (or differences listed)
- [ ] Env / gold-patch failures **not** counted as agent solves
- [ ] No peeking at `final_holdout` `patch` / `test_patch` for prompt edits
- [ ] No rewriting candidate from this run’s LORO fold failures then re-citing this CV
- [ ] Metrics below come from this run’s artifacts (not memory / vibes)
- [ ] If aborted: reason written; partial metrics marked `incomplete=true`



## Config snapshot

Paths copied into `config/` (list them):

- `agent.yaml`
- `eval_config.yaml`
- `prompts/*`
- `sub_agents/*`
- `configs/sampling.yaml`
- adapters: none / path
- harness version / docker image / swegemma pin:
- model serving (vLLM flags, TP, dtype):



## Split


| Set                    | N tasks | Source file                           |
| ---------------------- | ------- | ------------------------------------- |
| protocol               |         | `smoke` / `loro` / `final_holdout`    |
| final_holdout (locked) |         | `_splits/cv_v1/final_holdout_ids.txt` |
| dev                    |         | `_splits/cv_v1/dev_ids.txt`           |
| smoke                  |         | `_splits/cv_v1/smoke_ids.txt`         |
| loro folds             | 4       | `_splits/cv_v1/loro/fold_*/`          |


Copied into this exp: `splits/` (+ `splits/protocol.txt`).

## Metrics (aggregate)

Copy numbers from `metrics.json` — do not invent.


| Metric                      | Value  |
| --------------------------- | ------ |
| eval_protocol               |        |
| resolve_rate (micro)        |        |
| resolve_rate_mean_folds     | (LORO) |
| resolve_rate_std_folds      | (LORO) |
| n_solved / n_eval           |        |
| n_no_patch                  |        |
| n_invalid_patch             |        |
| n_timeout                   |        |
| n_env_error (denom policy?) |        |
| median_wall_s               |        |
| p90_wall_s                  |        |
| mean_tool_calls             |        |
| median_tool_calls           |        |
| seeds                       |        |




### LORO per fold (if protocol=loro)

From `metrics_by_fold.json`:


| fold_id       | test_repo | n_eval | resolve_rate | median_wall_s |
| ------------- | --------- | ------ | ------------ | ------------- |
| fold_fastapi  | fastapi   |        |              |               |
| fold_rich     | rich      |        |              |               |
| fold_requests | requests  |        |              |               |
| fold_httpx    | httpx     |        |              |               |




### vs parent


| Metric                  | parent | this | delta |
| ----------------------- | ------ | ---- | ----- |
| resolve_rate            |        |      |       |
| resolve_rate_mean_folds |        |      |       |
| median_wall_s           |        |      |       |
| mean_tool_calls         |        |      |       |


Decision: **keep** / **reject** / **inconclusive** / **baseline** — reason in one sentence.  
(Harness/prompt keep requires LORO; ship requires final_holdout.)

## Failure taxonomy (counts)


| Bucket                 | Count | Notes |
| ---------------------- | ----- | ----- |
| bad_localization       |       |       |
| right_file_wrong_patch |       |       |
| tool_loop              |       |       |
| context_blowup         |       |       |
| timeout                |       |       |
| env_error              |       |       |
| other                  |       |       |




## What was done

Bullet list of concrete actions (files changed, commands run). Link artifacts:

- Raw logs: `logs/`
- Per-task: `per_task.jsonl`
- Metrics: `metrics.json` (+ `metrics_by_fold.json` if LORO)
- Config: `config/`



## Next experiment (if any)

One proposed follow-up with a single change.