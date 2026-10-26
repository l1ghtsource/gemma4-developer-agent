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

Closed all12 at2026-10-26T17:58:47.625756Z, controller exit0 after2200.102seconds;
owner/controller groups are absent. Five repaired semantic candidates, five
repair-not-possible holds, one insufficient-issue hold and one technical failure.
All80 unique responses are costed:1,378,930 prompt and501,725 completion tokens,
including443,173 reported reasoning tokens; no unknown, uncosted, non-success or
truncated responses. This is not a population estimate or executable qualification.

The exact-source audit passed with946 unchanged pins. It includes Zotero's empty
test-alignment stage:116,293 input tokens leave13,755 completion tokens after the
reserve, below the16,384 minimum. The separate repair-size proof did not cover that
review stage. A redundant supplemental reader failed because it incorrectly expected
the stage directory to be absent; the empty directory was already covered by the
main audit. Preserve that failure without rerunning it or changing the passed audit.

Selected manual review read all12 contracts/outcomes, all13 repair proposals, all
five final test/reference reviews and selected source files. It did not inspect all
80 native reasoning fields or prove every positive claim. The technical threshold
was met, but the semantic threshold was not: Virtuoso's cleaned issue loses the
explicit same-volume atomic-replacement constraint while its preservation judge
reasons about the production patch instead of the retained issue text. Its tests
also retain install-layout assumptions. AgentOps removes the exact header format
constraint but conditionally skips version inclusion when the version helper fails.
PyTeal now removes the unrelated EcSubgroupCheck return-type requirement from tests.

Reject this profile for scale and defer a broader pilot. Next address complete-source
context representation across review stages and separate original-to-current issue
preservation from reference correctness, with requirement-specific evidence. New
technical and finite live controls must precede another bounded pilot. No old record
promotion, task execution, trajectories or training; full scale still needs direct
human approval. Evidence remains under the registered node job's completed-audit-v1
and selected-semantic-review-v1; compact closure metadata is mirrored locally.
