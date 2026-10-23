# DeepSeek private task-quality controls

## Hypothesis and protocol

Test whether the frozen private task reviewer accepts four coherent original
requests and detects eight explicit defects: solution disclosure, unrelated or
contract-breaking production changes, tests imposing a different contract, and
unavailable or contradictory specifications. The twelve new cases are synthetic;
none contains a completed task, trajectory, judge answer or expected label in its
model input. Task IDs and target labels remain outside semantic requests.

This is a semantic control study, not a teacher solve score or actual task admission.
Use the exact source-local-v3 task reviewer, policy, schema and unchanged strict
decoded citation/length validation. The schema grammar permits JSON escapes.
Controls require four questions in order and exact original-source quotations.
A correct quote alone does not establish a correct semantic decision.

## Frozen inputs and budget

[run.json](run.json) binds the original cases, targets, config, policy and technical
registration. Source-local-v3 has289 pinned files. Local DeepSeek-V4.1-Flash uses
launch0909 revision314113f8a7dadb388215396ba5fbee2c610a04d6, TP4 on GPU4–7,
and the healthy graph-serving profile at node-local9591. This is not the refreshed
1017 checkpoint or proof of hosted API equivalence.

One request per case, two workers, no automatic retries, temperature0.1, LOW native
reasoning,8192 completion tokens including reasoning,131072 context,900 seconds
per case and6000 controller seconds. Maximum12 requests/98304 completion tokens.
Seed is unspecified; no paired randomness or quality comparison is claimed.
No SDK, native task, fixture or training executes. Preserve failed calls, partial
outputs and unknown cost; these do not become semantic detections.

The source2 task-wire official/serving CPU proof and source3 request-control proof
completed separately. They establish technical behavior with synthetic data only.
The first registration helper failed before writing a registration or making a
model call because its dependency path omitted the existing unidiff package.
That failure and original helper are preserved; a new registration revision adds
the exact dependency paths used by the completed CPU controls. Policy, cases and
source code remain unchanged.

## Decision rule

Require all four positive cases to pass every question, all eight negatives to
refuse their predeclared target question, all twelve to complete their original
provider and citation audits, and complete known cost. Report every other judgment
and disagreement as well. A failure rejects the current reviewer for automatic
admission; do not reinterpret a technical refusal as semantic success.
Passing controls would permit a separately registered review of eligible actual
tasks. It does not pass the independent strict69 factual/30 public trajectory
contract, approve a task, qualify a trajectory or authorize training.

## Results and decision

All12 completed in305.20 controller seconds: all four positive cases passed all
questions and all eight negative cases refused their predeclared target. The new
saved-data audit recomputed each complete request, original answer, strict decoder,
exact quotations, prompt count and provider usage with no source-wire/citation errors.
All12 responses are unique and fully costed:21790 prompt tokens,23249 completion
including16965 reasoning tokens;0 unknown, uncosted or non-success responses.
Summed503.65 call seconds include queue/concurrency and are not GPU-hours or price.

The original producer summary reported zero calls because case directories were
outside the inherited cost reader's artifacts subtree. It remains unchanged and
cost-invalid. The separate completed audit owns the actual cost above. A future
source4 path correction and two new batch tests preserve invalid-answer costs and
unanswered-request uncertainty; they do not change model inputs or old outputs.

Root read all12 original synthetic contexts, all48 assessments/evidence and all12
native reasoning fields. Target defects are supported. Extra alignment refusals in
the unavailable-attachment and contradictory cases have scope limitations recorded
in [the manual review](artifacts/manual-semantic-inspection.json). Inability to
verify an unknown specification does not prove a proposed patch wrong, and this
study does not require every regression test suite to cover every clause.

Keep the unchanged reviewer policy for one bounded actual-task review after the
future driver accounting proof. Twelve simple unseeded controls do not establish
real-task precision/recall, trajectory69/30 readiness or Gemma improvement. No actual
task, trajectory or training example is admitted by this study.
