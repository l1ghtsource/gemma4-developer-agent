# Split `cv_v1` — smoke → LORO-dev → final holdout

Frozen protocol for **harness + prompt** validation (and later as the train/`final_holdout` cut for Phase C).  
Do **not** edit id lists after the first scored experiment; cut `cv_v2` if the definition must change.

## Design

```text
all public tasks (data/tasks.jsonl)
├── final_holdout   temporal last ~20% per repo     → ship gate / train holdout ONLY
└── dev             remaining ~80%
    ├── smoke       small stratified subset of dev → infra / harness debug ONLY
    └── LORO        leave-one-repo-out on full dev → PRIMARY keep/reject for prompts/harness
```

Repos = `fastapi` | `rich` | `requests` | `httpx` (use the `repo` field as stored in tasks).

## How to generate (once)

1. Load `data/tasks.jsonl`; group by `repo`; sort each group by `created_at` ascending.
2. **final_holdout:** last **20%** of each repo (round up ≥1 if repo has ≥5 tasks) → `final_holdout_ids.txt`.
3. **dev:** all remaining ids → `dev_ids.txt`.
4. **smoke:** from `dev`, take a stratified sample (~3–5 per repo, ~12–20 total), fixed seed `42` → `smoke_ids.txt`. Prefer mix of older/newer within dev if easy; document if not.
5. **LORO folds** under `loro/fold_<repo>/`:
   - `test_ids.txt` = all `dev` tasks with that repo
   - `train_ids.txt` = all other `dev` tasks
6. Record counts per repo in the table below after generation.

## Files

| Path | Role |
|---|---|
| `final_holdout_ids.txt` | Never tune / train on these |
| `dev_ids.txt` | Universe for smoke + LORO |
| `smoke_ids.txt` | Fast infra checks |
| `loro/fold_fastapi/{train,test}_ids.txt` | Leave-fastapi-out |
| `loro/fold_rich/{train,test}_ids.txt` | Leave-rich-out |
| `loro/fold_requests/{train,test}_ids.txt` | Leave-requests-out |
| `loro/fold_httpx/{train,test}_ids.txt` | Leave-httpx-out |

One `instance_id` per line; no blanks; stable sort recommended.

## When to use which

| Protocol | Decision |
|---|---|
| `smoke` | Harness green / crash only — **not** ablation wins |
| `loro` | Prompt/harness keep/reject (micro resolve_rate + mean± folds) |
| `final_holdout` | Ship gate after LORO winner; Phase C train holdout |

## Honesty

- Do not peek at `final_holdout` patches/traces for prompt edits.
- Do not edit a candidate from LORO fold failures and re-cite that same LORO run.
- Prompt ablations: full LORO each time (8×H200 is enough); smoke only between for infra.

## Status / counts

**Not generated yet.** First Phase A harness-ready step: generate and commit these lists, then fill:

| Set | N | fastapi | rich | requests | httpx |
|---|---:|---:|---:|---:|---:|
| final_holdout | | | | | |
| dev | | | | | |
| smoke | | | | | |
| loro test fold_fastapi | | | | | |
| loro test fold_rich | | | | | |
| loro test fold_requests | | | | | |
| loro test fold_httpx | | | | | |
