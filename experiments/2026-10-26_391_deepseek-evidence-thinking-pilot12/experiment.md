# DeepSeek evidence and thinking pilot12

## Registered comparison

Test a bundled robustness revision after the stopped full queue390. Keep DeepSeek
thinking enabled and request up to65,536 completion tokens including reasoning.
The effective cap uses the complete input and131,072 context with1,024 tokens of
headroom; refuse below16,384 available output tokens. Do not truncate source text.
Requests have3,600-second timeouts, two workers, at most two repair/rejudge rounds,
60 total calls and a12-hour controller bound. No automatic retries or full queue.

The new protocol replaces free-copy quotations with exact source line coordinates,
separates original behavioral requirements from disclosed implementation recipes,
and supplies complete reference-patched production files when exact reconstruction
is available. No model answer is repaired. All original tasks and production
patches are immutable. Rejudge receives original and candidate sources without
previous verdicts or repair explanations. All four semantic checks remain required.

[Registration](config/registration.json), [selection](config/selection.json) and
[run](run.json) bind inputs and budgets before launch. The12-task cohort contains
three known technical failures from390 plus nine new distinct-repository tasks:
three mined, two external, two rebench and two smith. Selection is deterministic
source order within groups and development exposed. Report the regression three
separately. Compare initial acceptance with repair/rejudge rescue, and inspect
all judgments and edits. Historical outcomes do not provide isolated causality,
paired randomness, population yield or an independent semantic truth reference.

## Technical gates

Maintained Mac checks:3474passed,3skipped; Ruff, format, ty, docs, split and
pre-commit passed. Frozen source5 inherits source4 with only task-curation code
and tests replaced. Official3.12.15 mock boundaries and installed serving3.12.11
JSON grammar/context controls passed with319unchanged pins and no model/native
calls. Five subsequent actual synthetic model requests passed clean acceptance,
original recipe detection plus issue/test repair and fresh rejudge, and rejection
of a mismatched production reference. All five were costed;8,793 completion
including6,447 reported reasoning,10,250 prompt tokens. These controls are not
corpus yield or executable task verification.

## Result

Planned; no pilot outcome yet. Full4812 processing is not authorized by this run.
Accepted outputs are semantic candidates, not runtime or SFT-qualified records.
Changed tests invalidate inherited transition labels and need later native
revalidation. No repository program or fixture is executed by this pipeline.
