#384 — Blind DeepSeek native reasoning effort under Gemma limits

Canonical contract: [experiment_v2](../../skills/gemma4-developer-agent/experiments.md).
Validation: [cv_v2](../../skills/gemma4-developer-agent/validation.md).

## Registered before execution

This development comparison tests whether low or high native reasoning effort
produces more useful verified blind trajectories within the same student limits.
It uses the same first six source-order tasks from the development-exposed1000-task
pool. Each arm receives one fresh attempt per task; there are12 planned outcomes
and two global task workers. No historical trace, production reference, withheld
test, critic answer or evaluator feedback enters the actor context.

[run.json](run.json) binds the actual local DeepSeek-V4.1-Flash launch0909 revision,
the separately frozen285-file source pack, original snapshots, task IDs, healthy
environment mask, SDK, tokenizer encoder, policy files and technical proofs.
The maintained checkout and node checkout have different provenance; neither is
claimed byte-identical to the selected source pack. The refreshed1017 weights and
hosted API aliases are not claimed equivalent to this local checkpoint.

| Setting | Common protocol |
|---|---|
| Teacher | Local DeepSeek on GPU4–7; TP4,131072 context |
| Intentional change | Native actor reasoning effort low versus high |
| Actor sampling and caps | T0.2,4096 per response,8192 cumulative provider completion including reasoning |
| Student feasibility |32768 context/sequence,8192 generated including thinking/arguments/final,60 tools/turns,60s commands,360 estimated L4 seconds |
| Genuine reasoning and terminal | At least64 actual Gemma thinking tokens; one terminal submit and a real assistant final,106+newline107; observations masked |
| Native execution | Existing NativeSandbox; bounded preparation and prechecked immutable task images |
| Quality models | Same local DeepSeek, LOW/T0.1/32768 completion/131072 context |
| Wall caps |1800s per source attempt and quality view;21900s controller,22200s outer owner |
| Source request bound |12 attempts times at most60 turns =720; separate quality scope/coverage and wall caps, no asserted global HTTP counter cap |
| Randomness | Unseeded replicate0; no paired RNG or equal-compute claim |

The independent environment screen passed all six base/gold/repeated private
checks before research registration. A separate live transport probe passed three
fully costed requests covering parsed tools, native reasoning retained in history,
real final output and strict JSON. Those technical controls are not task solves or
semantic trajectory evidence. All original failed restoration/startup/control
artifacts remain preserved in technical diagnostics.

## Decision rule and outputs

Fix the first complete original-budget/native source before any quality judgment.
Each selected path receives fresh unchanged-action replay, Gemma encoding, double
native patch checks and the unchanged public/factual reviews. Retain every partial,
timeout, environment error, unstarted later stage and unknown request cost. A native
positive partial patch does not count as a complete demonstration.

After actual controller/owner exit and owned cleanup, a new registered exact-source
reader must recompute all request inputs, source/review settings, budgets, provider
lineage, SDK events, native/replay/encoding/masks/final and critic causal coverage.
Then inspect every outcome, whole retained native reasoning, gain/loss and reached
refusal before choosing a setting. Critic flips alone are not grounding gains.

All pilot records remain permanently quarantined, accepted=false and
training_qualified=false, with no SFT export or later promotion. Eligibility,
private-expert/full-factory qualification and the approved strict69 factual/30
public readiness contract remain mandatory for a future fresh qualified collection.
This run does not authorize training or a1000-task launch.

## Results and interpretation

The actual controller entered once at2026-10-23T18:44:12.955768Z, after exact input,
server identity and health checks. The [initial wire observation](artifacts/actual-started-report.json)
confirms identical public initial messages in both arms and actual LOW/HIGH native
thinking controls, T0.2 and4096 response caps. It records6 and10 issued requests at
that finite boundary, with5 and9 saved responses; the pending requests were still
in flight. This observation is not a completed cost or semantic audit.
The controller completed all12 planned outcomes at2026-10-23T20:11:38.747969Z,
after5245.794 outer seconds. Both process groups exited; owned cleanup found no
remaining containers and removed none in emergency cleanup. The original inputs
and run registration remain unchanged.

Both arms produced **0/6 complete budget/native paths**. Six outcomes exceeded the
student context/sequence limit, five ended in a length-truncated response at the
8192 provider-completion ceiling, and one refused an unobserved quoted standard
library implementation. The low Django outcome also records a container-removal
error that masked its original length error in the outer row; both saved errors
remain visible. A later engineering change preserves these errors separately in
future diagnostics without altering this source pack or any result.

No source submitted a patch. Two partial workspace patches reached repeated native
verification and failed; all other native checks were unstarted. All12 fresh quality
views were unstarted. These are partial-generation failures, not12 critic refusals.
Every record remains quarantined without export or later promotion.

The [new exact-source completed audit](artifacts/completed-analysis-compact.json)
passed after closure: every actual request, native assistant field, SDK result,
remaining response ceiling, partial student budget and reached native JUnit result
was recomputed. Its515 frozen inputs stayed unchanged; producer agreement holds
with no structural errors. It imported maintained Python under official3.12.15,
denied network/CUDA access and made no model, native or fixture calls.

All320 requests have unique completed costed responses, with0 unknown or uncosted:
5066851 prompt tokens and75703 completion tokens, including46565 reported reasoning
tokens. Low used154 responses/2385325 prompt/38011 completion; high used166/
2681526/37692. Summed call latency9809.575 seconds includes concurrent queue time,
not GPU-hours, an API price or real L4 time. See [metrics.json](metrics.json) and
[all planned outcomes](per_item.jsonl).

Reject both frozen effort profiles as collection winners on this cohort. There is
no observed effort advantage in complete-path yield. The separate
[semantic inspection](artifacts/semantic-inspection-compact.json) read all320 original
native response fields, including264 nonblank fields, all six complete issues,
attempt boundaries/reached refusals and selected actual observations. The source
audit binds all308 retained SDK actions. This scope is not independent truth
verification of every clause or every output interpretation.

Eleven literal Git-history commands actually executed despite the public policy:
stderr redirection made the bounded history recognizer return no recognized reads.
Those observations include actual base/ancestor history; this does not establish
that the gold patch was exposed. The future redirect-recognition fix is a new source
change, without historical repair. Both profiles also repeatedly recalled unshown
upstream code and anticipated hidden-test APIs. Their native reasoning is real and
contains useful probes/self-correction, but repetition and broad overlapping reads
prevent useful complete paths. Questions and hypothetical code are not all false
factual assertions. The low Guardrails path passed23 visible tests for its partial
fix, failed private native checks, then recognized the unfixed default case in its
last truncated thought. Visible green tests did not establish a complete solution.

Actor temperature0.2 was inherited from the previous teacher profile. The
[exact launch-revision model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md)
recommends1.0 temperature and0.95 or1.0 top-p. This motivates a new controlled
sampling comparison;384 does not establish temperature as the cause of repetition,
and the card's much larger context/output budgets do not transfer to Gemma.
New serving diagnostics and task-curation engineering
are separate work and do not change these results.
This small familiar development cohort cannot establish population yield or Gemma
improvement. H200 timing and fitted L4 time do not certify actual L4 throughput.

Technical input snapshots are in [config](config/), actual IDs in
[splits/eval_ids.txt](splits/eval_ids.txt). Full model/provider/native journals stay
on the node under the diagnostic job bound in the technical registration.
