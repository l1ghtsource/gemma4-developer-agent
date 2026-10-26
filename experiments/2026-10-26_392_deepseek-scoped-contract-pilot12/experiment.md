# DeepSeek scoped-contract pilot12

## Registered comparison

Use the same 12 immutable original training-development tasks exposed in
[391](../2026-10-26_391_deepseek-evidence-thinking-pilot12/experiment.md).
Original issue-only specification precedes patch/test exposure. For every candidate,
a separate disclosure request sees only that candidate issue; the alignment request
judges tests, production reference and requirement preservation. Combine disjoint
checks without overriding either output. Unsupported test requirements veto
acceptance. Repairs use disjoint source line ranges, preserving original bytes and
production patches; both reviews run afresh after each repair.

[Registration](config/registration.json), [selection](config/selection.json) and
[run](run.json) bind source7 and all settings before launch. Two workers, up to two
repair rounds, maximum108 model calls, thinking enabled, requested65,536 completion
including reasoning,131,072 context and3,600-second calls. The existing adaptive
headroom rule retains complete sources. The12-hour controller and no-resume rules
remain. No old response or verdict becomes a model input. This is a bundled
protocol comparison on development-exposed tasks, not population yield, isolated
component causality, paired randomness or equal consumed compute.

## Technical gates

Source6 line-repair and issue-only CPU controls passed, but its live synthetic
repair was wrongly refused because the rejudge confused an original recipe with
the cleaned candidate. Preserve that failure and all nine costed calls. Source7
separates those inputs and output schemas. Maintained checks:3500passed,3skipped;
Ruff, format, ty, docs, split and pre-commit passed. Official3.12.15 mocked scoped
routes and serving3.12.11 grammar/context controls passed with327unchanged pins.
The unchanged specification/line-repair proof is linked. New live controls passed
clean acceptance, recipe plus duplicated-test repair/rejudge, wrong-reference
rejection and missing-linked-context hold:13costed calls,19,049prompt,5,505completion
including2,349reported reasoning. Synthetic controls do not prove corpus quality.

## Result

Launched once at2026-10-26T14:50:12.264278Z, controller4086460/start59564728,
owner4086458. Server identity and inputs passed prelaunch checks. Inspect actual
saved exits and outputs for later progress. Audit every cost/request/derived version after closure and
review all outcomes and repairs before choosing the next bounded test. Full4812
processing is not authorized. Semantic exports remain unverified by execution;
changed test labels require remeasurement. No trajectories or training.
