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

Pending. All twelve cases remain in the denominator.
