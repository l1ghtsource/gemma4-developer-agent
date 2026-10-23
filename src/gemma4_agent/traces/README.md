# Compact Gemma trajectories under the L4 budget

Status: design approved on 2026-10-10; implemented on branch `msm1rnov/compact-traces`.
Pilot `pilot-v1` measured on 2026-10-11; see [Pilot result](#pilot-result).
Acceptance of compacted trajectories implemented and measured as `pilot-v2` on
2026-10-11; see [Pilot v2: compaction](#pilot-v2-compaction).

This module produces supervised fine-tuning trajectories that Gemma can reproduce
inside the competition budget. It belongs to stage C of the
[research plan](../../../about_task/gpt_research/deep-research-report.md): verified
trajectories before Gemma training. It does not change any frozen validation input.

## Hypothesis

Gemma solves considerably more tasks without a time limit than under the scoring
budget. Andrey's unbounded runs solved about as many public tasks as GLM-5.3-Flash,
while the best packaged agent solves 106/317 external317 tasks at 360 seconds of
virtual L4 time ([exp331](../../../experiments/2026-10-10_331_baseline-control360-cv2/experiment.md)).
Successful unbounded Gemma trajectories, compressed until they fit the budget and
re-verified by execution, are training targets that teach the same solutions with
fewer tokens and actions. The teacher is Gemma itself, so every retained step is
an action the student can produce, with the student's tokenizer and chat template.

The ceiling is the unbounded solve rate. Tasks Gemma never solves need a stronger
teacher later; the pipeline below is teacher-agnostic.

## Pilot scope

| In scope | Out of scope |
|---|---|
| About 300 SWE-rebench-V2 Python tasks | SFT/RL training and adapter export |
| Gemma teacher, one bounded and four unbounded runs per task | GLM, DeepSeek or Qwen teachers |
| Cost model, compression ladder, scripted replay, export, report | Kirill's mined tasks (added after access) |
| Docker environments on one 8×H100 server | cv_v2 evaluation of a trained model |

## Tasks

Source: [nebius/SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2),
CC-BY-4.0, pinned by dataset revision. Each row has a real issue, base commit, gold
`patch`, `test_patch`, FAIL_TO_PASS and PASS_TO_PASS lists, a prebuilt Docker image,
`install_config.test_cmd`, `install_config.log_parser` and LLM quality metadata.

Selection, applied in this order and counted in the report:

1. `language == "python"` and `log_parser == "parse_log_pytest"`.
2. Repository license in a permissive allowlist (MIT, MIT-0, BSD-2-Clause,
   BSD-3-Clause, Apache-2.0, ISC, Unlicense, CC0-1.0). `custom-check-github` and
   copyleft licenses are excluded from the pilot.
3. Exclude every repository in [cv_v2](../../../experiments/_splits/cv_v2/manifest.json)
   and the four public competition repositories (fastapi, rich, requests, httpx),
   matched by repository name under any owner because some repositories changed owners.
4. Quality metadata: all `detected_issues` false, `intent_completeness == "complete"`,
   empty `test_alignment_issues`, non-empty FAIL_TO_PASS.
5. Name inference: identifiers named in `interface` entries (for example
   `Method: Flags.__getattr__`) that the gold patch newly defines must appear in
   `problem_statement`. Otherwise the hidden tests require guessing a name, as in
   public task fastapi_15661.
6. At most three tasks per repository, then a deterministic sample of 300 ranked by
   SHA-256 of `compact-traces-pilot-v1:<instance_id>`.

The agent receives only `problem_statement`. `pr_description`, `interface`, the gold
patch and the tests never enter a solver container or prompt; `hints_text` is empty.

## Environments

Images are pulled from Docker Hub with an authenticated read-only token configured
by the user. The repository lives at `/<repo name>` with an editable install;
`/workspace` is an empty directory from the base image.

Container A (agent), one per run:

- `docker run` from the task image with `--network none --memory 4g --cpus 2`,
  matching the Kaggle sandbox limits.
- Move the repository to `/workspace` and replace its original path with a symlink to
  `/workspace`, so swegemma tools and the editable install both resolve.
- Append the organizer exclude patterns to `.git/info/exclude` and create the
  `baseline` commit. The organizer `pytest.ini` and `conftest.py` are deliberately
  not written: they override repository test configuration. This differs from the
  scoring sandbox and is recorded in every run.
- Integration replaces the swegemma sandbox manager, as Andrey's
  `swegemma_eval.py` does for its subprocess sandbox, with a Docker variant that
  selects the image per task. Exact hook points are taken from the pinned swegemma
  0.2.11 source.

Container B (verification), fresh from the same image per check:

1. Apply the agent patch after removing protected paths with the same rule as
   swegemma 0.2.11: `test_*.py`, `*_test.py`, Python files under `tests/`, `test/`
   or `testing/`, and `conftest.py`, `pytest.ini`, `.pytest.ini`, `pyproject.toml`,
   `tox.ini`, `setup.cfg`, `sitecustomize.py`, `usercustomize.py`,
   `_swegemma_stubs.py` and `*.pth`.
2. Apply `test_patch`.
3. Run `test_cmd` with a 600-second timeout and parse the log with a tested
   reimplementation of SWE-bench's `parse_log_pytest`, the parser every selected
   task declares.
4. Resolved means every FAIL_TO_PASS and every PASS_TO_PASS test passed.

Task gate before any model run:

- The gold patch resolves the task twice.
- The empty patch leaves at least one FAIL_TO_PASS test failing.
- No commit after the base is present: `git rev-list --all --not HEAD` and
  `git fsck --unreachable --no-reflogs` report no commit. The first inspected image
  (wtforms-614) satisfied this without cleaning.

## Rollouts

Serving matches scoring: `gemma-4-31b-it-qat-w4a16-ct` from Kaggle, the pinned
wheelhouse vLLM with the team's Gemma4 parser repair, `max_model_len=32768`,
`gemma4` tool and reasoning parsers and thinking enabled. Two TP1 replicas run on
GPUs 6 and 7, the devices allocated to this work. Weights and the official
wheelhouse are fetched on the server through short-lived signed download URLs
obtained on the controller, so the Kaggle token stays on the controller.

The agent package is the exp331 quality reference: its `agent.yaml`, `prompts/system.md`
and `configs/sampling.yaml` (temperature 0.2, top_p 0.95, 8192 output tokens,
thinking budget 4096). Only the evaluation budget and, for unbounded runs, the
temperature change:

| Run | Count | Budget | Temperature | Purpose |
|---|---:|---|---:|---|
| bounded | 1 | 360 s virtual L4 via the team's `l4_clock`, 40 tools, 60 turns, 60 s commands | 0.2 | Current solve rate under limits |
| unbounded | 4 | 30 min wall clock, 150 tools, 200 turns, 300 s commands | 0.6 | Trajectory source; pass@1 and pass@4 ceiling |

Each run stores `http_requests.jsonl` and `http_responses.jsonl` through the team's
`http_observer`, the swegemma trace, the extracted patch and the container B result.
Up to 24 concurrent agents (12 per replica, as in the team's pool) share the two
replicas. The single-task smoke run measures throughput; if the projected pilot
exceeds 24 hours, the number of unbounded samples is reduced and the change is
recorded in the pilot report.

## Cost model

Per model call, Andrey's sequential TP4 fit, as implemented in `l4_clock`:

```text
seconds = 0.0289 * completion_tokens + 0.00069 * new_prompt_tokens + 0.000055 * prompt_tokens
```

`completion_tokens` include thinking. `new_prompt_tokens` is the growth since the
previous call, or the whole prompt when it shrank after compaction. Measured command
time in container A is added. The teacher is Gemma, so recorded usage is already in
Gemma tokens.

Context compaction is part of the scoring harness: when an agent request reaches
14,336 prompt tokens, ADK sends Gemma a separate summarization request and continues
from the system instruction, the summary and the last five events. A summarization
request is a model call, so its L4 time counts like any other call; it is not a turn.
The cost records how many summarization requests ran.

A trajectory fits the budget when all of the following hold:

- virtual L4 time ≤ 330 s (10% margin under 360 s), summarization requests included;
- counted tool calls ≤ 40 and agent turns ≤ 60;
- every request, agent or summarization, has `prompt_tokens + 8192 ≤ 32768`.

## Compression ladder

Compression edits only model actions: thought plus tool call. Tool results are never
edited; replay regenerates them. Compaction in the source run does not hide any
action, because every action is present in the recorded responses; replay compacts
again wherever the compressed history reaches the threshold.

Each task tries the levels in order and keeps the first trajectory that passes
acceptance:

| Level | Operation | Model |
|---|---|---|
| L0 select | Take the successful unbounded run with the lowest cost. A successful bounded run that is not accepted natively is climbed first, from L1, and the unbounded run follows if it does not fit | No |
| L1 prune | Remove actions after the final `submit_patch`, invalid calls, failed `edit_file` attempts superseded by a later edit, exact repeats, and reads or searches whose result shares no path or identifier with any retained later action. Keep only the last check after the final edit | No |
| L2 shorten | Rewrite each retained thought to at most 80 tokens | Gemma as editor |

L1 never removes a read of a file region that a retained action later edits. The L2
editor sees only the problem statement, earlier retained steps with their results
and the next action. It never sees the gold patch, `test_patch`, test names or later
steps, so a rewritten thought cannot contain hindsight.

## Replay

A scripted model replaces Gemma during replay. It is an OpenAI-compatible endpoint
that returns the prepared assistant messages of one trajectory in order. The official
swegemma harness runs it in a fresh container A with the bounded budget and
`l4_clock`. Usage for each scripted response comes from the running Gemma server's
`/tokenize` endpoint with the Gemma chat template; completion tokens of tool-call
serialization are an approximation and are recorded as such.

This yields the exact requests a model sees during scoring: system instruction,
initial task message, tool schemas and tool-result encoding. The harness enforces
the budget itself. Replay is rejected when any action fails, the harness ends the
session or the scripted endpoint receives an unexpected request.

Summarization requests are not scripted. The endpoint recognizes them by the ADK
summarizer prompt and forwards them unchanged, with the harness's sampling
parameters, to the running Gemma server, then returns Gemma's summary and real usage.
The summary therefore describes the compressed history that replay actually built,
as it would during scoring. A summary from the source run is never reused: after
pruning or shortening it would describe removed steps.

The endpoint stays synchronized with the harness without counting messages, because
compaction removes older assistant messages from later requests. The assistant
messages in each agent request must be the most recently served scripted messages,
in order, matched by tool-call ids, or by content for messages without tool calls.
A request that fails this check is rejected as unexpected.

## Acceptance

A trajectory is accepted when:

1. every replayed action succeeds or fails exactly as it did in the source run (same
   error type), and no budget or timeout error is accepted;
2. the submitted patch resolves the task in container B;
3. the replayed run fits the budget defined in [Cost model](#cost-model);
4. every edited file was read earlier in the same trajectory;
5. no thought and no summary mentions a test function or test file that `test_patch`
   adds.

Compaction alone never rejects a trajectory. A resolved bounded run that already
satisfies criteria 2–5, ended without a harness error and has no action stopped by a
budget or timeout is accepted without replay at level `native`, compacted or not: its
requests and summaries were produced under the scoring budget.

## Export and storage

An accepted trajectory is split at its summarization requests into context segments.
Segment 0 runs from the first agent request to the first summarization request,
segment 1 from there to the next one, and so on. Each segment and each summarization
request becomes one JSONL row, so every row holds exactly one context the model saw:

```text
task_id, source_dataset, dataset_revision, image_digest, package_sha256,
teacher, sample_id, compression_level, row_kind, segment, loss_from, messages, tools,
l4_seconds_before, l4_seconds_after, tool_calls, turns, summaries, peak_prompt_tokens
```

| `row_kind` | `segment` | `messages` | `tools` | `loss_from` |
|---|---|---|---|---|
| `agent` | its segment | the segment's last agent request plus its response | the request's tool schemas | index of the first assistant message generated in this segment |
| `summary` | the segment it summarizes | the summarization request plus Gemma's summary | empty | 1 |

Messages before `loss_from` are context the model received: in segment 0 the system
instruction and task message; after compaction also the summary and the retained
events, whose assistant messages were already trained in the previous segment's row.
A trajectory without compaction gives one `agent` row with segment 0 and the same
messages as before. The trajectory fields (`l4_seconds_*`, `tool_calls`, `turns`,
`summaries`, `peak_prompt_tokens`) repeat on every row of a trajectory.

Rows come from the audit of the accepted run: the bounded run's own audit at level
`native`, the accepted replay's audit otherwise. Assistant turns are normalized to one
`reasoning_content` key, with provider fields and None values dropped. Chat-template
rendering and token-level loss masks belong to training.

Export repeats the hidden-test check on exactly the trained text: the content and
reasoning of every assistant message from `loss_from` on, summaries included. A
trajectory with a match is exported with none of its rows and is listed in
`<campaign>/export_rejected.json`. A segment that is not one growing context stops the
export with an error naming the task.
Datasets, logs and images live on the server under `~/gemma4-traces/<run>/`; Git holds
code, configuration and the pilot report.

## Status, resumption and failures

Every job ends with one status: gate jobs `gate_passed`, `gate_failed` or
`gate_error`; rollout jobs `rollout_done` or `rollout_error`; ladder jobs `accepted`,
`not_fit`, `no_success` or `ladder_error`. The report adds `pull_failed` for tasks
whose image could not be pulled and `pending` for tasks without a final status.
`replay_failed`, `verify_failed`, `budget_*` and `action_failed` are per-level reasons
inside ladder attempts, with the failing step where applicable. Completed units are
skipped on resume; jobs that ended with `*_error` rerun with `--retry-errors`.
`ladder --redo` archives every selected ladder status before recomputing it, for a rerun
under changed acceptance rules on the same rollouts; an interrupted redo resumes with a
plain `ladder`. `--instance-id` restricts the stage to given tasks.
An unhealthy model server stops the campaign with its state retained, as in
`kaggle_pool`. Nothing is dropped without a recorded status.

## Code layout

| Path | Responsibility |
|---|---|
| `src/gemma4_agent/traces/tasks.py` | Load, filter and sample SWE-rebench-V2 tasks |
| `src/gemma4_agent/traces/environment.py` | Container A setup inside a prebuilt task image |
| `src/gemma4_agent/traces/verify.py` | Container B verification and the task gate |
| `src/gemma4_agent/traces/harness.py` | Budget profiles and one official-harness container A run |
| `src/gemma4_agent/traces/trajectory.py` | Actions and tool results rebuilt from the HTTP audit |
| `src/gemma4_agent/traces/cost.py` | Virtual L4 cost and budget fit |
| `src/gemma4_agent/traces/compress.py` | Pruning, thought shortening and trajectory checks |
| `src/gemma4_agent/traces/scripted_model.py` | Scripted OpenAI-compatible transport |
| `src/gemma4_agent/traces/replay.py` | Replay through the official harness and acceptance |
| `src/gemma4_agent/traces/ladder.py` | Per-task compression ladder |
| `src/gemma4_agent/traces/jobs.py` | Gate, rollout and ladder jobs with status records |
| `src/gemma4_agent/traces/pool.py` | Resumable process pool |
| `src/gemma4_agent/traces/serving.py` | Gemma vLLM replicas on the allocated GPUs |
| `src/gemma4_agent/traces/export.py` | Dataset rows |
| `src/gemma4_agent/traces/report.py` | Funnel, headroom and cost report |
| `src/gemma4_agent/traces/teacher.py` | Teacher against student comparison of unbounded runs |
| `src/gemma4_agent/traces/hints.py` | Hint writing, validation and the leakage check |
| `src/gemma4_agent/traces/cli.py` | Command-line stages |
| `scripts/traces/run.py` | CLI entry point |
| `tests/traces/` | Offline behavioral tests |

## Testing

Tests are written before the code they cover and run offline on synthetic
trajectories and temporary files, as elsewhere in the repository. They cover the cost
formula against `l4_clock`, each pruning rule, the read-before-edit invariant, task
filters, the scripted endpoint and the export schema. Compaction is tested on a real
compacted audit from pilot-v1 (aaugustin__websockets-543, a public repository):
trajectory loading across the summary, summary forwarding, synchronization before and
after compaction, cost and the split into rows. One end-to-end technical run on the
server checks gate, rollout, compression, replay and export; a second one replays
every ladder level of two or three tasks that pilot-v1 rejected for compaction.
`make check` passes before every commit.

## Pilot report and scale decision

The report contains the selection and execution funnel, the headroom between the
bounded solve rate and unbounded pass@1/pass@4, cost distributions before and after
compression (median and p90 of L4 seconds, tool calls and output tokens, which are
mostly thinking), the contribution of each ladder level, the number of accepted
trajectories with compaction and of summarization requests, exported rows by kind and
three before/after examples.

Scale to more SWE-rebench tasks and Kirill's mined tasks when both hold:

- unbounded pass@4 exceeds the bounded solve rate by at least 10 percentage points;
- accepted trajectories cover at least 30% of tasks with any successful run.

Otherwise the funnel decides which stage to revise first.

## Pilot result

`pilot-v1` ran on 2026-10-10/11 with the code at this branch: SWE-rebench-V2 revision
`10483de0f50fe5da545942705a76c6150171af7f`, the exp331 package, Gemma 4 31B QAT on
two TP1 replicas (GPUs 6 and 7) and N = 4 unbounded samples per task. Rollouts took
about 5.5 hours at 24 workers, so the reduced sample count was not needed. The full
report and metrics are in [pilot-v1/report.md](pilot-v1/report.md) and
[pilot-v1/metrics.json](pilot-v1/metrics.json); the 88 exported rows (70 repositories,
3.7 MB) stay on the server in `~/gemma4-traces/pilot-v1/dataset.jsonl`.

| Stage | Tasks |
|---|---:|
| Selected | 300 |
| Image missing on Docker Hub (`pull_failed`) | 2 |
| Gate failed (gold patch fails: 41; empty patch unverifiable: 17) | 58 |
| Run (gate passed) | 240 |
| No resolved run (`no_success`) | 128 |
| Resolved by at least one run | 112 |
| Accepted: native 60, L0 4, L1 8, L2 16 | 88 |
| Not fit | 24 |

Headroom on the 240 run tasks: bounded solve rate 37.1%, unbounded pass@1 36.0%,
unbounded pass@4 45.0%.

| Accepted trajectories | Median before | Median after | p90 before | p90 after |
|---|---:|---:|---:|---:|
| L4 seconds | 114.1 | 88.1 | 272.9 | 183.4 |
| Tool calls | 10 | 10 | 17 | 15 |
| Output tokens | 3,248 | 2,479 | 8,131 | 5,440 |

Bounded runs needed a median of 202.7 L4 seconds (p90 371.2). L2 brought the three
largest examples from 358–418 to 59–88 L4 seconds, still resolving the task. 22 of
the 24 `not_fit` tasks failed because the replayed context reached the official
compaction threshold, which the scripted model rejects; the same rule rejected 11 of
12 natively rejected bounded runs in a mid-run check.

Scale decision: no. Accepted trajectories cover 79% of tasks with any successful run
(criterion: 30%), but unbounded pass@4 exceeds the bounded solve rate by only
7.9 percentage points (criterion: 10). The largest loss is unsolved tasks (128 of 240),
so the teacher stage comes first: more or stronger samples per task, not more
compression. Compaction in replay is the second loss.

Caveats: "after" output tokens and L4 seconds of replayed levels use the approximate
scripted completion count. Fourteen tasks from eight cv_v2 repositories listed under
historical owners were selected before name-based exclusion was added and were then
replaced; their job directories remain on the server and are not in the dataset.

## Pilot v2: compaction

pilot-v1 rejected every compacted trajectory, although compaction ran in 713 runs,
170 of them resolved (about 40% of resolved runs). pilot-v2 accepts compacted
trajectories as described in [Replay](#replay), [Acceptance](#acceptance) and
[Export and storage](#export-and-storage). It reuses pilot-v1's tasks, gate and
rollouts without change, and reruns only the ladder (`ladder --redo`, every task),
export and report in the same campaign directory. The report and metrics go to
`pilot-v2/` beside `pilot-v1/` and compare accepted tasks by level, compacted
trajectories, summarization requests, rows by kind and the scale decision.

Result, 2026-10-11 (full report in [pilot-v2/report.md](pilot-v2/report.md) and
[pilot-v2/metrics.json](pilot-v2/metrics.json)): the ladder for all 240 run tasks took
about 11 minutes on the two replicas; summaries were written live by Gemma during replay.

| | pilot-v1 | pilot-v2 |
|---|---:|---:|
| Accepted tasks | 88 | 109 |
| — native / L0 / L1 / L2 | 60 / 4 / 8 / 16 | 79 / 12 / 10 / 8 |
| Not fit | 24 | 3 |
| Accepted share of tasks with any successful run | 79% | 97% |
| Accepted trajectories with compaction | 0 | 45 |
| Summarization requests in accepted trajectories | 0 | 54 |
| Exported rows (agent / summary) | 88 / 0 | 163 / 54 |
| Repositories in the dataset | 70 | 83 |
| Accepted L4 seconds after compression, median / p90 | 88.1 / 183.4 | 141.0 / 279.7 |
| Accepted output tokens after compression, median / p90 | 2,479 / 5,440 | 3,879 / 8,021 |

Accepting compaction recovered 21 of the 24 tasks pilot-v1 could not fit and moved
19 tasks to native acceptance; the added trajectories are longer, which raises the
cost medians. The export-time hidden-test scan rejected no trajectory. The dataset
(217 rows, 8.2 MB) stays on the server in `~/gemma4-traces/pilot-v1/dataset.jsonl`;
the pilot-v1 export is kept beside it as `dataset.v1.jsonl`.

Scale decision: still no. Coverage of tasks with any successful run is 97%, but the
headroom criterion is unchanged (unbounded pass@4 exceeds the bounded solve rate by
7.9 percentage points; criterion 10), because rollouts were reused. The teacher stage
remains the first to revise.

## Teacher bake-off

`rollout --no-bounded --unbounded-samples 1` runs a package once per gate-passed task with
the unbounded profile only. The harness registers the model a package declares on its
top-level `model:` line, so a copy of the exp331 package with only that line changed runs
another served model under the same prompts, tools, sampling and budget. `compare-teacher
--teacher CAMPAIGN --student CAMPAIGN --output DIR` compares the teacher's `u1` with the
student's `u1`…`uN` on tasks finished in both: pass@1, the student's pass@N, tasks only the
teacher resolves, a repository-cluster bootstrap of the summed difference and costs.

Result, 2026-10-15 ([experiment 364](../../../experiments/2026-10-15_364_teacher-bakeoff-qwen/experiment.md)):
on the 240 pilot tasks, against Gemma's four unbounded runs (pass@1 0.360, pass@4 0.450),
Qwen3.8-27B reached pass@1 0.421 and Qwen3-Coder-Next 0.321. Qwen3.8-27B resolved only 9 of
the 132 tasks no Gemma run resolved, with 2.7 times Gemma's output tokens; neither model
met the registered usefulness criteria. Reports: [teacher-bakeoff/](teacher-bakeoff/).
Serving these models with the pinned vLLM needs the team's serving overlay, `--gdn-prefill-backend
triton` and a `--reasoning-config` for the thinking budget; the experiment's `run.json` lists
the exact settings.

## Hindsight hints

Stronger teachers add few tasks (above), so the next source of new trajectories is
Gemma itself on the tasks it never solves, given a short hint written from the gold
patch, after Hindsight Hint Distillation ([arXiv 2605.11556](https://arxiv.org/abs/2605.11556)).
The hint is removed before training: hinted runs are always replayed without it, so
exported rows contain only Gemma's own thoughts and actions under the scoring prompt.

**Tasks.** Gate-passed tasks with `no_success` in the campaign's ladder, that is, no
bounded or unbounded run resolved them. pilot-v1 has 128.

**Hint writer.** Gemma on the running replicas, chat completions with thinking on, at
temperature 0.2. Input: the issue, the gold patch, the FAIL_TO_PASS test ids, and the
failed attempt: the final patch of the cheapest unbounded run (first 3,000 characters)
and its verification result. Three levels, each self-contained, in English:

| Level | Content | Forbidden in addition to the rules below |
|---|---|---|
| `h1` direction | 1–2 sentences: what the failed attempt missed or what is conceptually wrong | Any code-like token (defined under Leakage check) of the hint that occurs in the gold patch but not in the issue |
| `h2` location | `h1` plus the file, module, class or function to change | — |
| `h3` behavior | `h2` plus the expected behavior the tests check, in words | — |

A hint is rejected and regenerated, up to three attempts per level, when it is longer
than 600 characters, contains a code fence or diff marker, repeats any gold-patch line
of 20 or more characters after whitespace normalization, or names a test function or
test file that `test_patch` adds (`names_hidden_tests`). A level with no valid hint
after three attempts is skipped and counted. `hints` writes `hints.jsonl` in the
campaign: instance id, level, hint or null, attempts and rejection reasons.

**Hinted rollouts.** `rollout --hinted` runs samples `h1a`, `h1b`, `h2a`, `h2b`, `h3a`,
`h3b` for each hinted task with the unbounded profile. The hint reaches the agent only
through the organizer row's `hints_text`, which swegemma renders as a `## Hints:`
section of the initial prompt; the gold patch and tests still never enter container A.
Hinted samples are never sources for `best_unbounded` or the headroom metrics.

**Ladder.** For a task whose only resolved runs are hinted, the ladder climbs from
`L0` with the cheapest resolved hinted run of the lowest level; native acceptance is
never used, because a native trajectory still contains the hint. Replay builds the
organizer row without `hints_text`, so every replayed request, summary and exported
row is hint-free. Accepted records carry `hint_level`.

**Leakage check.** Added to acceptance for hinted sources. Hint-only tokens are the
code-like tokens of the hint that the agent could not know without it: those that do not occur
(substring check) in the replay's initial user message, or in the problem statement when that
message is unavailable. A code-like token is a name of four or more characters, optionally
joined by `.` or `/`, that contains `_`, `.` or `/`, changes case from lower to upper, is
followed by `(` or lies inside backticks, together with its path components and dotted parts that
satisfy the same rule; plain English words, Python keywords and builtins never count. A token
matches model text case-sensitively with identifier boundaries; a token joined by `.` or `/`
counts as seen when the whole token, or each of its parts of two or more characters, has
appeared in earlier tool observations. The replayed trajectory is rejected when:

1. a thought, reply, summary or tool-call argument contains a hint-only token before
   that token first appears in a tool observation; or
2. a thought, reply or summary uses the word `hint`, `hints` or `hinted` (case-insensitive),
   except as part of "type hints" or "typing hints", or a tool-call argument does so inside a
   code comment or docstring.

Before a hinted source variant is replayed, rule 2 is applied to the text the replay would say
(thoughts, replies, tool-call arguments and the closing text); a variant that fails is recorded
as an attempt without a replay.

A rejected source falls through to the next resolved hinted run, as `not_fit` does.

**Report.** The campaign report adds a hinted funnel: tasks, valid hints per level,
tasks resolved per level, accepted after replay, rejected by the leakage check and
accepted rows by level.

**Decision after the probe on pilot-v1.** If at least 13 of the 128 tasks (10%) yield an
accepted hint-free trajectory, collect at scale on new eligible tasks and train. Fewer
than that stops this line: the literature reports no measurable SFT gain below about
2,000 trajectories, and a smaller yield cannot reach that from the remaining pool.

Result, 2026-10-23 (copy `~/gemma4-traces/pilot-v1-hints`, Gemma on four TP1 replicas on
GPUs 3–6; [hints-probe/](hints-probe/) holds the report, metrics and hints). All 384 hints
were valid; 4 needed a second attempt. The 768 hinted rollouts took 2.2 hours at 40
workers and the hint-free ladder 7 minutes.

| | h1 | h2 | h3 | Any |
|---|---:|---:|---:|---:|
| Tasks resolved with the hint (of 128) | 32 | 36 | 44 | 53 |
| Tasks accepted hint-free | 28 | 3 | 5 | 36 |
| Accepted rows | 50 | 7 | 11 | 68 |

36 of 128 passes the decision rule. The leakage check rejected 149 attempts on 50 tasks
(125 hint references, 24 hint-only tokens), which is why h2 and h3, whose hints name
locations, yield little after replay. Caveat: 35 of the 36 accepted trajectories were
accepted at `L2`, because their source thoughts referred to the hint and only the `L2`
thought rewrite removes such a reference; only one `L0` and one `L1` trajectory keep the
original thoughts. Inspected rewrites mostly state what the code just read shows, but some
state the hinted idea before the code is read (amoffat__sh-525). The three hinted rows
that contain the word "hint" have it in repository code or in the issue text, not from
the hint.

Scaling is bounded by the task pool: outside held-out repositories, 1,355 eligible tasks
are not in pilot-v1 (912 at 10 per repository). At pilot-v1's yield of 145 accepted
trajectories per 300 selected tasks, all of them give about 650 more trajectories.

## Risks

- Shortened thoughts may remove reasoning that hard tasks need. Only a trained model
  evaluated on cv_v2 answers this; the pilot does not.
- SWE-rebench environments differ from the scoring sandbox: Python versions, missing
  organizer `pytest.ini`/`conftest.py`, no `/wheels`.
- Docker Hub allows 200 authenticated pulls per 6 hours; 300 images need one night.
- Scripted completion token counts for tool calls are approximate.
- Self-distillation cannot exceed the unbounded solve rate.
- A regenerated summary may omit a detail that a later recorded thought refers to.
  Replay and verification reject trajectories whose actions then fail, but an
  accepted trajectory can still contain a thought that cites forgotten context.
- Replays with compaction are not deterministic: each replay writes a new summary.
- Each summarization request costs about 20 L4 seconds, so long compacted
  trajectories may still exceed 330 seconds.
