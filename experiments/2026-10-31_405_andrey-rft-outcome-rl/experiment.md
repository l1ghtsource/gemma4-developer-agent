# Andrey RFT-initialized outcome RL

Human instruction2026-10-31: stop our selection, initialize RL from Andrey's best
RFT line, train on his tasks, retain his validation, then try all permitted training
tasks excluding validation. Selection404 is stopped. No old run resumes.

Hypothesis: fresh native outcome groups and a conservative PPO update can improve
Andrey's fixed original L9 pi1 RFT checkpoint on his unchanged TUNE159. pi1 weights
b19967088253536a4941b068ae9d5eeec02c9833c0735fa3aced17569e5103fb are identical
in the training checkpoint and serving export. This line was chosen using earlier
adaptively reused development evidence; it is not an established globally best model.
No protected held-out results were read to choose it.

The original pi1 deployment system prompt is unreadable to our account. Use Andrey's
accessible nv-t07 actor plus the same pi1 adapter for both fresh collection and paired
validation. This declared harness choice prevents an exact replay claim for his old
pi1 results. His native evaluator, task/owner exclusions, TUNE159 without hints,
agent tools and budgets are retained. Actor contexts contain sanitized issue/base
source, never gold production/test patches or reward labels.

First collect4 fresh attempts on a deterministic32-task train screen spanning all
seven source labels. Retain all outcomes and costs; infrastructure failures are
censored and groups need4 evaluated attempts. Mixed binary native outcomes produce
RLOO advantages; all-success/all-failure groups provide no update. Do not substitute
old trajectories or successful-only RFT if signal is absent. Run untouched RFT on
TUNE159, train one epoch, reload the new adapter, then repeat TUNE159. Next collect
new4-attempt groups from the updated policy on all1752 original manifest train tasks,
train one epoch and repeat the same TUNE159. The113 RFT validation tasks and other
historical protected families stay outside training. No new split is drawn.

Reuse a frozen copy of Andrey's encoder and PPO trainer, not his GPU0–3 shell chains.
Binary reward replaces his historical time-shaped reward. Rank16/alpha32/layers28–59,
learning rate5e-5, effective batch16, one epoch per round,20480-token training context,
PPO clipping0.2/0.28, dual clip3, success CE anchor0.2, reference-NLL mask5. Reference
and initial adapters must match before updates. Assistant reasoning/actions are
trained; observations are masked. Encoder R1/parser round-trip checks remain enabled;
overlong examples are dropped with provenance. Negative token-mass balancing is
inherited with clipping1/3..3. Reference probabilities use BF16-dequantized QAT and
T-corrected softmax without nucleus truncation, so importance ratios are approximate;
this is not exact sampled-vLLM GRPO or a claim that the historical recipe now wins.

T0.7/top_p0.95,8192 completion tokens,4096 thinking;28tool calls/80turns/8virtual-L4
minutes,240second command timeout, pace1.0; same for validation. Four servers TP1
on our GPUs4–7/ports9604–9607,24 workers per pool/global48. No automatic retries or
controller wall deadline. Native infrastructure outcomes remain in denominators;
updated checkpoint quality is paired with the untouched RFT baseline, including
success counts, per-task gains/losses, repository variation, tool failures and cost.
Training reward/loss is not transfer. No final holdout access is registered.

Pre-launch checks:3953 local tests passed/3skipped; Ruff/format/ty/docs, frozen split
checks and pre-commit passed.11 new tests cover binary group weighting, censoring,
missing grades, duplicate/off-policy attempts and protected owner/task isolation.
Node evaluator/exporter/trainer imports and serving dry-run passed without model or
task execution. Runtime source/task manifests are pinned. Preparation failures and
unused partial runtimes are preserved; no research call entered from them.

The owner stops only the verified, owned DeepSeek group after stopped selection is
absent. It starts fresh Gemma servers, records actual process/model identities,
collects, exports and trains sequentially, and retains failures without overwrite.
Foreign GPUs0–3 and Andrey's checkout remain untouched. A later full-corpus expansion
needs its own exact dataset registration and the same validation exclusions; it is
human-authorized in scope but is not silently appended to these1752 task IDs.

Status: pilot training and both development evaluations closed; main1752-task
updated-policy collection running. The whole experiment remains incomplete.

First owner entered once09:25:57Z, stopped09:27:04Z before any model request or
training attempt. vLLM IPC paths inherited a directory longer than107 bytes. All four
server groups and owner are absent; GPUs4–7 are free. A distinct infrastructure-only
owner v2 uses dedicated short VLLM_RPC_BASE_PATH directories. Frozen worker, actor,
tasks, sampling and optimizer are unchanged; the first failure/registration are
retained. The old owner is never restarted. Continuation config is in
config/registration-ipc-v2.json.

Second owner v2 was intentionally stopped09:33:14Z before collection, after finding
that Andrey's shared uv cache is not writable by this account. No rollout/model
request or update entered. A distinct owner v3 uses an owned writable uv0.8.16 cache
and short native temporary directory; Python/shell worker bytes, actor and scientific
inputs remain equal. Old runtimes/registrations/failures remain intact. All GPUs4–7
were released; foreign0–3 were not touched. Configuration and writable-cache check
are recorded in config/registration-cache-v3.json.

Owner v3 entered09:36:38Z; four pi1 servers ready09:40:12Z and native collection
entered. Real model requests and native outcomes exist. Several sandbox extractions
and installs exhausted the21GiB /tmp filesystem. The owner was stopped09:43:24Z
and is absent; no optimizer phase entered. Preserve every completed/interrupted
attempt and audit costs before further collection. No automatic restart and no
training-quality conclusion. Move native workspaces to a suitably sized data-backed
filesystem before a separately recorded continuation.

The human authorized correction and relaunch in /data/projects/ryzhichkin.
Continuation v4 inherits exact worker/solver/evaluator/sampling/optimizer/task bytes
and uses data-backed native/cache/IPC directories. Official3.12.15 and serving3.12.11
checks passed real writes/capacity/tempfile placement and installed ZeroMQ bind;
maximum planned socket length87bytes. Local3961tests/3skips and split checks passed.
The controller requires80GiB free initially, retains40GiB during work, and terminates
only its own runtime on a storage failure. No model or task call in the CPU proof.

The stopped boundary has17outcomes:1pass/3fail/13infra,3missing attempts,65unique
costed journal records (523710prompt/26587completion including reasoning). End-to-end
cost remains incomplete. All241saved files are pinned and copied; the entered
ext group is skipped, with no replay or overwrite.27remaining pilot tasks receive
108new attempts. Training, baseline/checkpoint TUNE159 and the subsequent1752-task
round retain the original plan. Export continues the same rank16 LoRA, not a second
adapter on a merged base. Registration: config/registration-storage-v4.json.

Continuation v4 actually entered2026-10-31T10:02:49.212385Z, owner2525898,
start101040419/UID1517. Four pi1 servers ready10:06:07Z; retained group skipped
without new calls, first remaining native pool2536605 entered10:06:12Z. Actual worker
environment uses /data/projects/ryzhichkin/t405d and owned uv cache;24workers and new
native journals observed. First inspected fresh response: openai/pi1, tool_calls,
4234prompt/137completion, provider chatcmpl-8aeac556f5b0d228. This is a finite routing
and storage observation, not cohort quality, complete cost or optimizer progress.
Existing heartbeat renamed and resumed for RL monitoring every15minutes; no old
curation resumes.

All108fresh pilot attempts closed10:38:52Z:44pass/64fail, including5ordinary session
timeouts and zero new infrastructure errors. The241retained old files stayed equal.
The fresh pilot audit found2150unique costed responses,18784939prompt and785994
completion tokens including reasoning; two responses ended at their output cap.
All observed wire attempts were1. This is saved-journal cost, not a claim of complete
interrupted end-to-end cost.

Seven mixed groups existed before encoding; five eligible groups yielded20trajectories
and38examples,491901tokens/118537supervised tokens. Saved encoder spans contain
99347thought/15451action/3739final target tokens and no supervised observation spans.
Mask consistency against saved spans and encoder checks passed; this audit did not
independently rerender all journal roles. Three PPO updates completed11:11:17Z with
finite logged metrics and positive finite gradients. Initial/reference log probabilities
were bit-equal on the actual first batches. The frozen reference stayed unchanged.
Export contains424BF16 LoRA tensors, rank16,129333352bytes, no reference adapter;
new weight SHA299b0dfade6a6efbef8efdb312e1cade797156e5204911a6d6e1f77f3241e7be.
Both actor directories match the export and actual vLLM reload/validation calls exist.
Original RFT bytes are preserved in the previous-adapter directories. Runtime load
does not establish logit equivalence between the training and serving engines.

Untouched RFT TUNE159 closed11:03:42Z with58pass/101fail; pilot RL closed11:44:42Z
with50pass/109fail. Both use the exact same159IDs, isolated from1752train IDs.
Paired task outcomes:47both pass,98both fail,11baseline-only,3RL-only. All saved
responses are uniquely identified and costed: baseline2926responses/25823083prompt/
1162303completion; pilot RL2834responses/25217965prompt/1282195completion, all
completion inclusive of reasoning. Baseline has13session timeouts and one turn-budget
failure; pilot RL has17session timeouts. These are ordinary failures, not infrastructure
censoring. This is one stochastic draw per policy on adaptively used development
validation, not paired RNG or a blind population estimate. The pilot shows no gain.

The registered main1752-task round entered11:44:42Z with the newly exported policy
and fresh4-attempt groups. It remains running without changing validation, scientific
inputs or active artifacts. No main-round update or result is claimed. The closed
audit hashes and scoped evidence paths are in metrics.json; full journals remain node.
