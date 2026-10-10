# Verified teacher trajectory factory

This component freezes a diverse mined development cohort, collects wide-budget
teacher solutions with the supported ADK agent and tools, independently verifies
production patches, asks a separate model call for compact actions, executes those
actions in a new base-only workspace, verifies again, and exports Gemma SFT records.

The original `w4-nvg` files and the derived teacher/student policies are separate
pinned artifacts. Teacher substitutions include GLM-5.3-Flash, 128K context, larger
budgets and permission for targeted behavioral checks. They are not an unchanged
Gemma baseline. No training or Kaggle submission occurs here.

## Inputs and execution

Use an accepted native release containing sanitized solver tasks, base-only
snapshots and separately stored evaluator evidence. Freeze source/config hashes,
owner-family exclusions, licenses, image IDs, policies and 100 task IDs before
teacher inference. Never reselect IDs by results. The first five fixed IDs test
the complete path before resuming the same cohort.

Repository checks use Python 3.13 with `uv run --locked`. Live ADK execution uses
the pinned official Python 3.12 evaluator environment and its SDK. Transformers
5.13.1 is declared in the `trajectories` extra. The native environment archives use
a dedicated Docker socket, immutable images, no network, no host credentials or
evaluator mounts, a read-only root and an unprivileged writable workspace.

CLI entry point: `python -m scripts.trajectories.collect`. `prepare` requires
`--release`, `--output`, `--config`, `--policy`, and the evaluation metadata
`--exclude-manifest`. `run --output PATH --limit 5` executes the fixed initial gate;
`run --output PATH` resumes remaining IDs; `export --output PATH` rebuilds the
current SFT export. A full run automatically audits the completed export.
`revise --parent PATH --output NEW_PATH --config FILE --policy PATH` retains exactly
the parent's IDs and pinned environments while freezing a separately registered
implementation. `audit --output PATH --require-complete` independently checks
artifact hashes, repeated verdicts, real observations, budgets and loss labels,
then writes `sft-audited.jsonl` and cost/reserve diagnostics. Use the registered
source snapshot for research runs and pin additional audit code before execution.
`python -m scripts.trajectories.report --output PATH --experiment PATH` records
actual outcomes and costs in the experiment. Its `--require-complete` mode requires
every planned outcome and the completed export audit; pending cases retain their
denominator. Report code is separate from the frozen inference producer.

Audit version2 binds every SFT action, intention and observation to the compact
plan and fresh execution ledger. It recomputes both native verdicts from their
JUnit files, checks patch/evidence hashes, reconciles provider summaries against
request/response journals, and recomputes stored budgets and loss labels. When
this audit is added to an already running collection, pin its separate analysis
source before use; keep the frozen inference source unchanged. The final export
must pass the stricter audit after the controller's original automatic audit.

## Isolation and acceptance

The teacher receives the original issue and clean base only. The compressor sees
observable successful execution and saved reasoning. Plans may contain intentions,
tool names and arguments; observations are forbidden. Withheld tests, expected
values, native test labels and reference patches remain in the independent
controller/verifier. Failed verification never supplies hidden outputs to retries.

Both original and replay patches must pass two clean native verifications with
all predeclared FAIL-to-PASS and PASS-to-PASS behavior retained, no missing tests,
new skips or runtime errors. Test/config changes and empty patches reject export.
Actual replay failures and budget diagnostics may guide another compression.
Original long traces and every rejected attempt remain available.

Version2 uses 16384 output tokens per teacher call and ADK context compaction at
64000 prompt tokens. The summarizer includes actual function calls and results,
has an8192 output cap, and shares the audited provider client. The immutable issue
is also present in the effective teacher instruction. Provider requests are
journaled before execution; unanswered calls remain unknown cost.

Compression includes the final independently verified teacher patch and actual
ledger without duplicate prompt history. If the full ledger exceeds GLM input
capacity, tokenizer-guided selection retains whole unmodified records, prioritizes
final-patch source paths and records all omitted indices. The full original remains
available. Failed compression or changed behavior still rejects export.

The pilot permits up to three teacher attempts and four compression attempts per
successful teacher. Export selects the first passing replay per task. Report
first-attempt success, any-attempt success, compression retention and export yield
with the full planned denominator; retries are not pass@1.

## Student budgets and SFT representation

Configured compression targets are independent: maximum context, serialized
sequence, total generated tokens, tool calls, turns, per-command watchdog and
estimated L4 time. The pilot targets 32768 context/sequence tokens, 8192 total
generated tokens, 28 total tool calls, 60 turns, 60 seconds per command and
360 estimated L4 seconds. These are chosen research targets, not organizer rules.

Gemma's real local tokenizer and chat template serialize tool arguments as objects
and concise intentions as `reasoning_content`. Tokenization counts `input_ids`,
including full policy, task, declarations and observations. Export contains
messages, declarations, provenance, actual token IDs, labels and a loss mask.
Only assistant intentions/actions/final responses have targets. Real observations
remain masked even when the Gemma template embeds them inside a model turn.

The L4 estimate uses `0.0289 × output + 0.00069 × new_prompt + 0.000055 × prompt`
plus actual replay tool time. Teacher/compressor costs are recorded separately.
For the 12-hour/120-task objective retain 7200 seconds reserve; check aggregate
estimated cost rather than treating a per-task ceiling as a runtime certificate.
H200 measurements and successful deterministic replay do not certify L4 inference
or prove that Gemma can reproduce the solution.

## Artifacts

The collection root owns `manifest.json`, `config.json`, sanitized `tasks.jsonl`,
`policy/`, pinned `solver/snapshots/`, controller-only `evaluator/`, per-task
`artifacts/`, `status.json` and `sft.jsonl`. Provider JSON is losslessly compressed
and retains complete requests, responses, reasoning, tokens and wall time without
credentials. ADK events, actual tool results, source patches, compression plans,
replay observations and independent verification logs are separate artifacts.
Keep bulk data on the node and synchronize only code and compact research evidence.

Unknown benchmark or teacher pretraining overlap remains explicit. The isolation
claim is limited to declared evaluation owners and conservative public benchmark
exclusions. No unseen-repository quality claim follows from this pilot.
