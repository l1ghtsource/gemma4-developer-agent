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
Aggregate source, quality and cost fields remain null in [metrics.json](metrics.json),
and no task outcome is claimed in [per_item.jsonl](per_item.jsonl) until closure.
This small familiar development cohort cannot establish population yield or Gemma
improvement. H200 timing and fitted L4 time do not certify actual L4 throughput.

Technical input snapshots are in [config](config/), actual IDs in
[splits/eval_ids.txt](splits/eval_ids.txt). Full model/provider/native journals stay
on the node under the diagnostic job bound in the technical registration.
