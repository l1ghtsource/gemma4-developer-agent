# DeepSeek compact repair pilot12

## Registered comparison

Use the same twelve immutable original development-exposed training tasks as
[393](../2026-10-26_393_deepseek-source-bound-behavioral-pilot12/experiment.md).
Measure whether logical-line repairs, source-specific citation bounds and required
support, lossless base-plus-patch reference representation, and compact repair JSON
reduce technical failures while retaining semantic checks. This is a bundled change
from393, with unchanged temperature0.6, thinking, original inputs and budgets.
It does not isolate a component effect, pair randomness, equalize consumed compute,
or estimate population yield. No old answers or verdicts become new model inputs.

[Registration](config/registration.json), [selection](config/selection.json),
[IDs](config/task-ids.json) and [run](run.json) bind frozen source11 before launch.
Two workers, up to two repair rounds, maximum144 requests, requested65,536 completion
including reasoning,131,072 context,1,024 reserve and16,384 minimum completion
headroom. Calls have a3,600-second limit and the controller12hours. No source
truncation or automatic retries. Originals and production patches remain immutable.
Changed tests require execution remeasurement; exports remain semantic candidates.

## Technical evidence

Local checks passed3606tests with3skips, plus lint/format/ty/docs/splits/pre-commit.
New official and installed-serving controls prove the exact compact repair route,
three synthetic mocked outcomes, five tokenizer/context agreements and two previously
oversized saved input boundaries. All five schemas and four nonrepair requests are
identical to source10; its30grammar controls are linked without rerunning them.
The new runtime measures Zotero110004input/20044output and WhichLLM89718/40330.
Those old contract/verdict objects are used only for offline token measurement,
never sent to the model in this pilot. Newly generated answers can differ in length.

Source10 fresh live synthetic controls passed all four declared expectations with
17costed responses: optional background accepted, recipe plus unnecessary identity
assertion repaired and rejudged, wrong reference rejected, essential missing behavior
held. All decoded answers and the repair were read; rationale defects remain recorded.
This is finite evidence, not exhaustive semantic truth. The live repair deleted a
line; nonempty line-splice boundaries have unit/mock proof rather than live proof.
Compact serialization itself is measured prospectively in this new pilot.

## Decision rule

At most one technical failure among12 and no confirmed semantic false acceptance
in selected source review are necessary before considering a broader bounded pilot.
They do not authorize the full4812queue. Review every outcome and derived issue/test
change, preserve all unknown/failed costs, and examine the unresolved PyTeal extra
bug-fix versus compatibility issue. A new exact-source audit follows actual closure,
owner/controller exit and cleanup. Partial abort requires an actual-boundary audit.
No old repair, acceptance promotion, trajectories, training or task execution.

## Result

Entered once at2026-10-26T17:22:07.525930Z after the actual persistent-server identity,
GPU assignment, health and served-root checks. Owner189264/controller189271 are
bound by saved process start ticks. No final outcomes yet. Full scale requires later
direct human approval. A status writer failed before mutation because it expected an
absolute owner interpreter argument; the actual relative invocation resolves to the
registered official interpreter. The failure and partial mirror archive are retained;
a distinct corrected writer records the actual running state. No model retry occurred.
